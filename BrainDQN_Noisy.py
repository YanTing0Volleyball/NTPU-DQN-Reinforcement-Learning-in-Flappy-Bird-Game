import tensorflow.compat.v1 as tf 
tf.disable_v2_behavior()
import numpy as np 
import random
from collections import deque 
import matplotlib.pyplot as plt
import math

# Hyper Parameters:
FRAME_PER_ACTION = 1
GAMMA = 0.99 # decay rate of past observations
OBSERVE = 5000. # timesteps to observe before training
REPLAY_MEMORY = 50000 # number of previous transitions to remember
BATCH_SIZE = 32 # size of minibatch
UPDATE_TIME = 100 # target network update frequency

# Noisy Net Parameters
SIGMA_INIT = 0.5  # Initial noise parameter

try:
    tf.mul
except:
    # For new version of tensorflow
    # tf.mul has been removed in new version of tensorflow
    # Using tf.multiply to replace tf.mul
    tf.mul = tf.multiply

class NoisyLinear:
    """Noisy Linear Layer for Noisy DQN"""
    
    def __init__(self, input_size, output_size, sigma_init=SIGMA_INIT, name="noisy_linear"):
        self.input_size = input_size
        self.output_size = output_size
        self.sigma_init = sigma_init
        self.name = name
        
        # Factorized noise - more efficient than independent noise
        self.use_factorized = True
        
        # Initialize parameters
        with tf.variable_scope(self.name):
            # Weight parameters
            self.weight_mu = tf.Variable(
                tf.random_uniform([input_size, output_size], 
                                 -1/math.sqrt(input_size), 1/math.sqrt(input_size)),
                name="weight_mu"
            )
            self.weight_sigma = tf.Variable(
                tf.constant(sigma_init/math.sqrt(input_size), 
                           shape=[input_size, output_size]),
                name="weight_sigma"
            )
            
            # Bias parameters
            self.bias_mu = tf.Variable(
                tf.random_uniform([output_size], 
                                 -1/math.sqrt(input_size), 1/math.sqrt(input_size)),
                name="bias_mu"
            )
            self.bias_sigma = tf.Variable(
                tf.constant(sigma_init/math.sqrt(input_size), 
                           shape=[output_size]),
                name="bias_sigma"
            )
            
            if self.use_factorized:
                # Factorized noise
                self.epsilon_input = tf.placeholder(tf.float32, [input_size], name="epsilon_input")
                self.epsilon_output = tf.placeholder(tf.float32, [output_size], name="epsilon_output")
                
                # Compute noise
                epsilon_weight = tf.matmul(
                    tf.expand_dims(self.epsilon_input, 1),
                    tf.expand_dims(self.epsilon_output, 0)
                )
                epsilon_bias = self.epsilon_output
            else:
                # Independent noise
                self.epsilon_weight = tf.placeholder(tf.float32, [input_size, output_size], name="epsilon_weight")
                self.epsilon_bias = tf.placeholder(tf.float32, [output_size], name="epsilon_bias")
                
                epsilon_weight = self.epsilon_weight
                epsilon_bias = self.epsilon_bias
            
            # Noisy weights and biases
            self.weight = self.weight_mu + self.weight_sigma * epsilon_weight
            self.bias = self.bias_mu + self.bias_sigma * epsilon_bias
    
    def __call__(self, x):
        return tf.matmul(x, self.weight) + self.bias
    
    def sample_noise(self):
        """Sample noise for the layer"""
        if self.use_factorized:
            # Factorized Gaussian noise
            epsilon_input = self._f(np.random.randn(self.input_size))
            epsilon_output = self._f(np.random.randn(self.output_size))
            return {
                self.epsilon_input: epsilon_input,
                self.epsilon_output: epsilon_output
            }
        else:
            # Independent Gaussian noise
            return {
                self.epsilon_weight: np.random.randn(self.input_size, self.output_size),
                self.epsilon_bias: np.random.randn(self.output_size)
            }
    
    def _f(self, x):
        """Factorized noise function"""
        return np.sign(x) * np.sqrt(np.abs(x))

class BrainNoisyDQN:

    def __init__(self, actions):
        # init replay memory
        self.replayMemory = deque()
        # init some parameters
        self.timeStep = 0
        self.actions = actions
        
        # init Q network
        with tf.variable_scope("main_network"):
            self.stateInput, self.QValue, self.network_params, self.noisy_fc_main = self.createQNetwork()
        
        # init Target Q Network
        with tf.variable_scope("target_network"):
            self.stateInputT, self.QValueT, self.target_network_params, self.noisy_fc_target = self.createQNetwork()
        
        # Copy operations for target network
        self.copyTargetQNetworkOperation = []
        for target_param, main_param in zip(self.target_network_params, self.network_params):
            self.copyTargetQNetworkOperation.append(target_param.assign(main_param))
        
        self.createTrainingMethod()
        
        # saving and loading networks
        self.saver = tf.train.Saver()
        self.session = tf.InteractiveSession()
        self.session.run(tf.initialize_all_variables())
        checkpoint = tf.train.get_checkpoint_state("saved_networks")
        if checkpoint and checkpoint.model_checkpoint_path:
            self.saver.restore(self.session, checkpoint.model_checkpoint_path)
            print("Successfully loaded:", checkpoint.model_checkpoint_path)
        else:
            print("Could not find old network weights")
        
        self.recent_episode_rewards = []
        self.current_episode_rewards = 0
        self.highest_reward = 0
        
        self.recent_episode_pipe = []
        self.current_episode_pipe = 0
        self.highest_pipe = 0
        
        self.episode_counter = 0
        self.step_loss = []
    
    def plot_diagram(self):
        fig, axs = plt.subplots(2, 1, figsize=(8, 10))
        
        # Reward subplot
        axs[0].plot(self.recent_episode_pipe, color='blue')
        axs[0].set_title('Reward')
        axs[0].set_xlabel('Episode')
        axs[0].set_ylabel('Reward')
        
        # Loss subplot
        axs[1].plot(self.step_loss, color='red')
        axs[1].set_title('Loss')
        axs[1].set_xlabel('Time Step')
        axs[1].set_ylabel('Loss')
        
        plt.tight_layout()
        plt.savefig('noisy_dqn_loss_and_reward.png')
    
    def createQNetwork(self):
        # Convolutional layers (same as original DQN)
        W_conv1 = self.weight_variable([8, 8, 4, 32])
        b_conv1 = self.bias_variable([32])
        
        W_conv2 = self.weight_variable([4, 4, 32, 64])
        b_conv2 = self.bias_variable([64])
        
        W_conv3 = self.weight_variable([3, 3, 64, 64])
        b_conv3 = self.bias_variable([64])
        
        # Regular fully connected layer
        W_fc1 = self.weight_variable([1600, 512])
        b_fc1 = self.bias_variable([512])
        
        # Input layer
        stateInput = tf.placeholder("float", [None, 80, 80, 4])
        
        # Convolutional layers
        h_conv1 = tf.nn.relu(self.conv2d(stateInput, W_conv1, 4) + b_conv1)
        h_pool1 = self.max_pool_2x2(h_conv1)
        
        h_conv2 = tf.nn.relu(self.conv2d(h_pool1, W_conv2, 2) + b_conv2)
        
        h_conv3 = tf.nn.relu(self.conv2d(h_conv2, W_conv3, 1) + b_conv3)
        
        h_conv3_flat = tf.reshape(h_conv3, [-1, 1600])
        h_fc1 = tf.nn.relu(tf.matmul(h_conv3_flat, W_fc1) + b_fc1)
        
        # Noisy fully connected layer for Q-values
        noisy_fc = NoisyLinear(512, self.actions, name="noisy_fc")
        QValue = noisy_fc(h_fc1)
        
        # Collect all network parameters
        network_params = [W_conv1, b_conv1, W_conv2, b_conv2, W_conv3, b_conv3, 
                         W_fc1, b_fc1, noisy_fc.weight_mu, noisy_fc.weight_sigma,
                         noisy_fc.bias_mu, noisy_fc.bias_sigma]
        
        return stateInput, QValue, network_params, noisy_fc
    
    def copyTargetQNetwork(self):
        self.session.run(self.copyTargetQNetworkOperation)
    
    def createTrainingMethod(self):
        self.actionInput = tf.placeholder("float", [None, self.actions])
        self.yInput = tf.placeholder("float", [None])
        Q_Action = tf.reduce_sum(tf.mul(self.QValue, self.actionInput), reduction_indices=1)
        self.cost = tf.reduce_mean(tf.square(self.yInput - Q_Action))
        self.trainStep = tf.train.AdamOptimizer(1e-6).minimize(self.cost)
    
    def trainQNetwork(self):
        # Step 1: obtain random minibatch from replay memory
        minibatch = random.sample(self.replayMemory, BATCH_SIZE)
        state_batch = [data[0] for data in minibatch]
        action_batch = [data[1] for data in minibatch]
        reward_batch = [data[2] for data in minibatch]
        nextState_batch = [data[3] for data in minibatch]
        
        # Step 2: calculate y
        y_batch = []
        
        # Sample noise for target network
        target_noise_dict = self.noisy_fc_target.sample_noise()
        
        QValue_batch = self.QValueT.eval(feed_dict={
            self.stateInputT: nextState_batch,
            **target_noise_dict
        })
        
        for i in range(0, BATCH_SIZE):
            terminal = minibatch[i][4]
            if terminal:
                y_batch.append(reward_batch[i])
            else:
                y_batch.append(reward_batch[i] + GAMMA * np.max(QValue_batch[i]))
        
        # Sample noise for main network
        main_noise_dict = self.noisy_fc_main.sample_noise()
        
        _, loss = self.session.run([self.trainStep, self.cost], feed_dict={
            self.yInput: y_batch,
            self.actionInput: action_batch,
            self.stateInput: state_batch,
            **main_noise_dict
        })
        self.step_loss.append(loss)
        
        # Save network every 10000 iteration
        if self.timeStep % 10000 == 0:
            self.saver.save(self.session, 'saved_networks/' + 'network' + '-noisy-dqn', global_step=self.timeStep)
            # Plot current training process
            self.plot_diagram()
        
        if self.timeStep % UPDATE_TIME == 0:
            self.copyTargetQNetwork()
    
    def setPerception(self, nextObservation, action, reward, terminal):
        newState = np.append(self.currentState[:, :, 1:], nextObservation, axis=2)
        self.replayMemory.append((self.currentState, action, reward, newState, terminal))
        if len(self.replayMemory) > REPLAY_MEMORY:
            self.replayMemory.popleft()
        if self.timeStep > OBSERVE:
            # Train the network
            self.trainQNetwork()
        
        if reward == 1:
            self.current_episode_pipe += 1
        
        # Record last 100 step reward
        self.current_episode_rewards += reward
        if terminal:
            self.recent_episode_pipe.append(self.current_episode_pipe)
            self.recent_episode_rewards.append(self.current_episode_rewards)
            if self.highest_reward < self.current_episode_rewards:
                self.highest_reward = self.current_episode_rewards
                self.saver.save(self.session, 'saved_networks/' + 'network' + '-noisy-dqn' + '-best', global_step=self.timeStep)
            if self.highest_pipe < self.current_episode_pipe:
                self.highest_pipe = self.current_episode_pipe
            self.current_episode_rewards = 0
            self.current_episode_pipe = 0
            self.episode_counter += 1
        
        avg_reward = np.mean(self.recent_episode_rewards[-100:]) if self.recent_episode_rewards else 0
        avg_pipe = np.mean(self.recent_episode_pipe[-100:]) if self.recent_episode_pipe else 0
        
        # Print info
        state = ""
        if self.timeStep <= OBSERVE:
            state = "observe"
        else:
            state = "train"
        
        print("TIMESTEP", self.timeStep, "/ STATE", state, \
              "/ 100AVG_REWARD", avg_reward, \
              "/ 100AVG_PIPE", avg_pipe, "/ EPISODE", self.episode_counter, \
              "/ HIGHEST_REWARD", self.highest_reward, "/ HIGHEST_PIPE", self.highest_pipe)
        
        self.currentState = newState
        self.timeStep += 1
    
    def getAction(self):
        # Sample noise for action selection
        noise_dict = self.noisy_fc_main.sample_noise()
        
        QValue = self.QValue.eval(feed_dict={
            self.stateInput: [self.currentState],
            **noise_dict
        })[0]
        
        action = np.zeros(self.actions)
        action_index = 0
        
        if self.timeStep % FRAME_PER_ACTION == 0:
            # No epsilon-greedy needed - noise is built into the network
            action_index = np.argmax(QValue)
            action[action_index] = 1
        else:
            action[0] = 1  # do nothing
        
        return action
    
    def setInitState(self, observation):
        self.currentState = np.stack((observation, observation, observation, observation), axis=2)
    
    def weight_variable(self, shape):
        initial = tf.truncated_normal(shape, stddev=0.01)
        return tf.Variable(initial)
    
    def bias_variable(self, shape):
        initial = tf.constant(0.01, shape=shape)
        return tf.Variable(initial)
    
    def conv2d(self, x, W, stride):
        return tf.nn.conv2d(x, W, strides=[1, stride, stride, 1], padding="SAME")
    
    def max_pool_2x2(self, x):
        return tf.nn.max_pool(x, ksize=[1, 2, 2, 1], strides=[1, 2, 2, 1], padding="SAME")