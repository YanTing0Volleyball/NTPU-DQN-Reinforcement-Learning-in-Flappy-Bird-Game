import cv2
import sys
sys.path.append("game/")
import wrapped_flappy_bird as game
from BrainDQN_Nature import BrainDQN
from BrainDQN_Noisy import BrainNoisyDQN
from BrainDQN_Double import BrainDoubleDQN
from BrainDQN_Dueling import BrainDuelingDQN
from BrainDQN_Rainbow import BrainRainbowDQN
import numpy as np
import matplotlib.pyplot as plt

# TERMINAL_STEP = 300001
# TERMINAL_STEP = 200001
TERMINAL_STEP = 100001

# preprocess raw image to 80*80 gray image
def preprocess(observation):
	observation = cv2.cvtColor(cv2.resize(observation, (80, 80)), cv2.COLOR_BGR2GRAY)
	ret, observation = cv2.threshold(observation,1,255,cv2.THRESH_BINARY)
	return np.reshape(observation,(80,80,1))

def show_preprocessed_image(observation, title="Preprocessed Image"):
    print("Shape:", observation.shape, "Dtype:", observation.dtype)  # Debug info
    # Ensure the image is a NumPy array with numeric dtype
    img = observation.squeeze()
    if img.dtype == object or not np.issubdtype(img.dtype, np.number):
        img = np.array(img, dtype=np.uint8)  # Convert to uint8
    plt.figure(figsize=(5, 5))
    plt.imshow(img, cmap='gray')
    plt.title(title)
    plt.axis('off')
    plt.show()

def playFlappyBird():
	# Step 1: init BrainDQN
	actions = 2
	# brain = BrainDQN(actions)
	# brain = BrainNoisyDQN(actions)
	# brain = BrainDoubleDQN(actions)
	# brain = BrainDuelingDQN(actions)
	brain = BrainRainbowDQN(actions)
	# Step 2: init Flappy Bird Game
	flappyBird = game.GameState()
	# Step 3: play game
	# Step 3.1: obtain init state
	action0 = np.array([1,0])  # do nothing
	observation0, reward0, terminal = flappyBird.frame_step(action0)
	observation0 = cv2.cvtColor(cv2.resize(observation0, (80, 80)), cv2.COLOR_BGR2GRAY)
	ret, observation0 = cv2.threshold(observation0,1,255,cv2.THRESH_BINARY)
	brain.setInitState(observation0)

	# show_preprocessed_image(observation0, "Initial Preprocessed Image")

	# Step 3.2: run the game
	for step in range(TERMINAL_STEP):
		action = brain.getAction()
		nextObservation,reward,terminal = flappyBird.frame_step(action)
		nextObservation = preprocess(nextObservation)

		# show_preprocessed_image(nextObservation, f"Preprocessed Image at Step {step + 1}")

		brain.setPerception(nextObservation,action,reward,terminal)

def main():
	playFlappyBird()

if __name__ == '__main__':
	main()