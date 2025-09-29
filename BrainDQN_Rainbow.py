import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
import math
import uuid

# Hyper Parameters
FRAME_PER_ACTION = 1
GAMMA = 0.99  # decay rate of past observations
OBSERVE = 10000.  # timesteps to observe before training
REPLAY_MEMORY = 50000  # number of previous transitions to remember
BATCH_SIZE = 32  # size of minibatch
UPDATE_TIME = 100 # target network update frequency

# Noisy Net Parameters
SIGMA_INIT = 0.01  # Initial noise parameter for Noisy layers

try:
    tf.mul
except:
    tf.mul = tf.multiply

class NoisyLinear:
    """Noisy Linear Layer for Noisy DQN"""
    
    def __init__(self, input_size, output_size, sigma_init=SIGMA_INIT, name="noisy_linear"):
        self.input_size = input_size
        self.output_size = output_size
        self.sigma_init = sigma_init
        self.name = name
        
        # Factorized noise for efficiency
        self.use_factorized = True
        
        # Initialize parameters
        with tf.variable_scope(self.name):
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
                self.epsilon_input = tf.placeholder(tf.float32, [input_size], name="epsilon_input")
                self.epsilon_output = tf.placeholder(tf.float32, [output_size], name="epsilon_output")
                epsilon_weight = tf.matmul(
                    tf.expand_dims(self.epsilon_input, 1),
                    tf.expand_dims(self.epsilon_output, 0)
                )
                epsilon_bias = self.epsilon_output
            else:
                self.epsilon_weight = tf.placeholder(tf.float32, [input_size, output_size], name="epsilon_weight")
                self.epsilon_bias = tf.placeholder(tf.float32, [output_size], name="epsilon_bias")
                epsilon_weight = self.epsilon_weight
                epsilon_bias = self.epsilon_bias
            
            self.weight = self.weight_mu + self.weight_sigma * epsilon_weight
            self.bias = self.bias_mu + self.bias_sigma * epsilon_bias
    
    def __call__(self, x):
        return tf.matmul(x, self.weight) + self.bias
    
    def sample_noise(self):
        if self.use_factorized:
            epsilon_input = self._f(np.random.randn(self.input_size))
            epsilon_output = self._f(np.random.randn(self.output_size))
            return {
                self.epsilon_input: epsilon_input,
                self.epsilon_output: epsilon_output
            }
        else:
            return {
                self.epsilon_weight: np.random.randn(self.input_size, self.output_size),
                self.epsilon_bias: np.random.randn(self.output_size)
            }
    
    def _f(self, x):
        return np.sign(x) * np.sqrt(np.abs(x))

class BrainRainbowDQN:
    def __init__(self, actions):
        self.replayMemory = deque()
        self.timeStep = 0
        self.actions = actions
        
        # Initialize Q network (main)
        with tf.variable_scope("main_network"):
            self.stateInput, self.QValue, self.network_params, self.noisy_value, self.noisy_advantage = self.createQNetwork()
        
        # Initialize Target Q Network
        with tf.variable_scope("target_network"):
            self.stateInputT, self.QValueT, self.target_network_params, self.noisy_valueT, self.noisy_advantageT = self.createQNetwork()
        
        # Copy operations for target network
        self.copyTargetQNetworkOperation = []
        for target_param, main_param in zip(self.target_network_params, self.network_params):
            self.copyTargetQNetworkOperation.append(target_param.assign(main_param))
        
        self.createTrainingMethod()
        
        # Saving and loading networks
        self.saver = tf.train.Saver()
        self.session = tf.InteractiveSession()
        self.session.run(tf.global_variables_initializer())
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
        axs[0].plot(self.recent_episode_pipe, color='blue')
        axs[0].set_title('Reward')
        axs[0].set_xlabel('Episode')
        axs[0].set_ylabel('Reward')
        
        axs[1].plot(self.step_loss, color='red')
        axs[1].set_title('Loss')
        axs[1].set_xlabel('Time Step')
        axs[1].set_ylabel('Loss')
        
        plt.tight_layout()
        plt.savefig('rainbow_dqn_loss_and_reward.png')
    
    def createQNetwork(self):
        W_conv1 = self.weight_variable([8, 8, 4, 32])
        b_conv1 = self.bias_variable([32])
        W_conv2 = self.weight_variable([4, 4, 32, 64])
        b_conv2 = self.bias_variable([64])
        W_conv3 = self.weight_variable([3, 3, 64, 64])
        b_conv3 = self.bias_variable([64])
        W_fc1 = self.weight_variable([1600, 512])
        b_fc1 = self.bias_variable([512])
        
        stateInput = tf.placeholder("float", [None, 80, 80, 4])
        
        h_conv1 = tf.nn.relu(self.conv2d(stateInput, W_conv1, 4) + b_conv1)
        h_pool1 = self.max_pool_2x2(h_conv1)
        h_conv2 = tf.nn.relu(self.conv2d(h_pool1, W_conv2, 2) + b_conv2)
        h_conv3 = tf.nn.relu(self.conv2d(h_conv2, W_conv3, 1) + b_conv3)
        h_conv3_flat = tf.reshape(h_conv3, [-1, 1600])
        h_fc1 = tf.nn.relu(tf.matmul(h_conv3_flat, W_fc1) + b_fc1)
        
        # Dueling DQN: Value and Advantage streams with Noisy layers
        noisy_value = NoisyLinear(512, 1, name="noisy_value")
        noisy_advantage = NoisyLinear(512, self.actions, name="noisy_advantage")
        
        value = noisy_value(h_fc1)
        advantage = noisy_advantage(h_fc1)
        
        QValue = value + (advantage - tf.reduce_mean(advantage, axis=1, keep_dims=True))
        
        network_params = [
            W_conv1, b_conv1, W_conv2, b_conv2, W_conv3, b_conv3, 
            W_fc1, b_fc1,
            noisy_value.weight_mu, noisy_value.weight_sigma,
            noisy_value.bias_mu, noisy_value.bias_sigma,
            noisy_advantage.weight_mu, noisy_advantage.weight_sigma,
            noisy_advantage.bias_mu, noisy_advantage.bias_sigma
        ]
        
        return stateInput, QValue, network_params, noisy_value, noisy_advantage
    
    def copyTargetQNetwork(self):
        self.session.run(self.copyTargetQNetworkOperation)
    
    def createTrainingMethod(self):
        self.actionInput = tf.placeholder("float", [None, self.actions])
        self.yInput = tf.placeholder("float", [None])
        Q_Action = tf.reduce_sum(tf.mul(self.QValue, self.actionInput), reduction_indices=1)
        self.cost = tf.reduce_mean(tf.square(self.yInput - Q_Action))
        self.trainStep = tf.train.AdamOptimizer(1e-6).minimize(self.cost)
    
    def trainQNetwork(self):
        minibatch = random.sample(self.replayMemory, BATCH_SIZE)
        state_batch = [data[0] for data in minibatch]
        action_batch = [data[1] for data in minibatch]
        reward_batch = [data[2] for data in minibatch]
        nextState_batch = [data[3] for data in minibatch]
        
        y_batch = []
        # Sample noise for target network
        target_noise_value = self.noisy_valueT.sample_noise()
        target_noise_advantage = self.noisy_advantageT.sample_noise()
        target_noise_dict = {**target_noise_value, **target_noise_advantage}
        
        # Sample noise for main network
        main_noise_value = self.noisy_value.sample_noise()
        main_noise_advantage = self.noisy_advantage.sample_noise()
        main_noise_dict = {**main_noise_value, **main_noise_advantage}
        
        # Double DQN: Main network selects action, target network evaluates
        QValue_batch = self.QValue.eval(feed_dict={
            self.stateInput: nextState_batch,
            **main_noise_dict
        })
        QValueT_batch = self.QValueT.eval(feed_dict={
            self.stateInputT: nextState_batch,
            **target_noise_dict
        })
        
        for i in range(0, BATCH_SIZE):
            terminal = minibatch[i][4]
            if terminal:
                y_batch.append(reward_batch[i])
            else:
                action_index = np.argmax(QValue_batch[i])
                y_batch.append(reward_batch[i] + GAMMA * QValueT_batch[i][action_index])
        
        # Train with noise for main network
        _, loss = self.session.run([self.trainStep, self.cost], feed_dict={
            self.yInput: y_batch,
            self.actionInput: action_batch,
            self.stateInput: state_batch,
            **main_noise_dict
        })
        self.step_loss.append(loss)
        
        if self.timeStep % 10000 == 0:
            self.saver.save(self.session, 'saved_networks/network-rainbow-dqn', global_step=self.timeStep)
            self.plot_diagram()
        
        if self.timeStep % UPDATE_TIME == 0:
            self.copyTargetQNetwork()
    
    def setPerception(self, nextObservation, action, reward, terminal):
        newState = np.append(self.currentState[:, :, 1:], nextObservation, axis=2)
        self.replayMemory.append((self.currentState, action, reward, newState, terminal))
        if len(self.replayMemory) > REPLAY_MEMORY:
            self.replayMemory.popleft()
        if self.timeStep > OBSERVE:
            self.trainQNetwork()
        
        if reward == 1:
            self.current_episode_pipe += 1
        
        self.current_episode_rewards += reward
        if terminal:
            self.recent_episode_pipe.append(self.current_episode_pipe)
            self.recent_episode_rewards.append(self.current_episode_rewards)
            if self.highest_reward < self.current_episode_rewards:
                self.highest_reward = self.current_episode_rewards
                self.saver.save(self.session, 'saved_networks/network-rainbow-dqn-best', global_step=self.timeStep)
            if self.highest_pipe < self.current_episode_pipe:
                self.highest_pipe = self.current_episode_pipe
            self.current_episode_rewards = 0
            self.current_episode_pipe = 0
            self.episode_counter += 1
        
        avg_reward = np.mean(self.recent_episode_rewards[-100:]) if self.recent_episode_rewards else 0
        avg_pipe = np.mean(self.recent_episode_pipe[-100:]) if self.recent_episode_pipe else 0
        
        state = "train" if self.timeStep > OBSERVE else "observe"
        
        print("TIMESTEP", self.timeStep, "/ STATE", state, \
              "/ 100AVG_REWARD", avg_reward, \
              "/ 100AVG_PIPE", avg_pipe, "/ EPISODE", self.episode_counter, \
              "/ HIGHEST_REWARD", self.highest_reward, "/ HIGHEST_PIPE", self.highest_pipe)
        
        self.currentState = newState
        self.timeStep += 1
    
    def getAction(self):
        noise_value = self.noisy_value.sample_noise()
        noise_advantage = self.noisy_advantage.sample_noise()
        noise_dict = {**noise_value, **noise_advantage}
        
        QValue = self.QValue.eval(feed_dict={
            self.stateInput: [self.currentState],
            **noise_dict
        })[0]
        
        action = np.zeros(self.actions)
        if self.timeStep % FRAME_PER_ACTION == 0:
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