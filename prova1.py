import numpy as np
import random
import subprocess
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import os
import sys
import matplotlib.pyplot as plt
from datetime import datetime

# 1. Definizione della rete neurale
class DQN(nn.Module):  #Crea una nuova classe chiamata DQN che eredita da torch.nn.Module, la classe base di tutti i modelli in PyTorch.
    def __init__(self, state_size, action_size):  #inizializza la rete
        super(DQN, self).__init__() #Chiama il costruttore della superclasse (nn.Module) per inizializzare correttamente il modello.
        self.fc1 = nn.Linear(state_size, 256)#Primo strato fully connected: trasforma l'input dallo spazio state_size a uno spazio di 256 dimensioni.Ogni neurone dell'input è connesso a tutti quelli dell'output.
        self.fc2 = nn.Linear(256, 256) # Aiuta a catturare relazioni non lineari complesse.
        self.fc3 = nn.Linear(256, action_size)#L'output rappresenta i valori Q stimati per ciascuna azione possibile nello stato corrente.
        self.dropout = nn.Dropout(0.2) # spegne casualmente il 20% dei neuroni durante l'allenamento
        
    def forward(self, x): #Definisce come i dati passano attraverso la rete durante la previsione (in avanti).
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)

# 2. Agente DQN
#class DQNAgent:
#    def __init__(self, state_size, action_size): # inizializza nuovo agente
#        self.state_size = state_size
#        self.action_size = action_size
#        self.memory = deque(maxlen=100000) # Esperienze recenti salvate in una coda 
#        self.gamma = 0.9
#        self.epsilon = 1.0
#        self.epsilon_min = 0.01
#        self.epsilon_decay = 0.9999
#        self.learning_rate = 1e-5
#        self.batch_size = 128
#        self.model = DQN(state_size, action_size) #La rete neurale che predice i Q-value #(valori delle azioni).
#        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
#        self.criterion = nn.MSELoss()#Funzione di perdita: Errore quadratico medio (MSE) #tra Q-predetto e Q-target.
#        self.loss_history = []
        

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=50000)
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.99995
        self.learning_rate = 1e-5
        self.batch_size = 64
        self.tau = 0.001  # Per il soft update
        self.model = DQN(state_size, action_size)
        self.target_model = DQN(state_size, action_size)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = nn.MSELoss()
        self.loss_history = []
        self.update_target_frequency = 20
        self.train_step_count = 0

    def update_target_network(self):
        for target_param, param in zip(self.target_model.parameters(),      
            self.model.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)


    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
        
    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        state = torch.FloatTensor(state)
        with torch.no_grad():
            act_values = self.model(state)
        return torch.argmax(act_values).item()
        
    def replay(self):
        if len(self.memory) < self.batch_size:
            return
        minibatch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor(np.array([t[0] for t in minibatch], dtype=np.float32))
        actions = torch.LongTensor([t[1] for t in minibatch])
        rewards = torch.FloatTensor(np.array([t[2] for t in minibatch], dtype=np.float32))
        next_states = torch.FloatTensor(np.array([t[3] for t in minibatch], dtype=np.float32))
        dones = torch.FloatTensor(np.array([t[4] for t in minibatch], dtype=np.float32))
        current_q = self.model(states).gather(1, actions.unsqueeze(1))
        # Double DQN
        next_actions = self.model(next_states).argmax(1).unsqueeze(1)
        next_q = self.target_model(next_states).gather(1, next_actions).squeeze(1).detach()
        target = rewards + (1 - dones) * self.gamma * next_q
        loss = self.criterion(current_q.squeeze(), target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)  # Gradient clipping
        self.optimizer.step()
        self.loss_history.append(loss.item())
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.train_step_count += 1
        if self.train_step_count % self.update_target_frequency == 0:
           self.update_target_network()

# 3. Funzioni di supporto
def generate_initial_state():
    max_attempts = 1  # Limite massimo di tentativi
    for attempt in range(max_attempts):
        state = {
            "Qe": random.randint(-10, 10),
            "Qmu": random.randint(-10, 10),
            "Q_phi": random.randint(-10, 10),
            "Q_theta": random.randint(-10, 10),
            "alpha": np.random.randint(0, 6, size=7).tolist(),
            "beta": np.random.randint(0, 6, size=7).tolist(),
            "gamma": np.random.randint(0, 6, size=4).tolist(),
            "delta": np.random.randint(0, 6, size=4).tolist(),
        }
        _, reward = call_fortran(state, (0, 0))  # Azione neutra
#        if reward != -100.0:  # Stato valido
        return state
        print(f"Attempt {attempt+1}: Invalid initial state, retrying...")
#    raise ValueError(f"Failed to generate a valid initial state after {max_attempts} attempts")


def generate_actions():
    actions = []
    for param_index in range(26):  # 4 (Q) + 7 (alpha) + 7 (beta) + 4 (gamma) + 4 (delta)
        actions.append((param_index, 1))
        actions.append((param_index, -1))
    return actions

def state_to_array(state):
    return np.array([
        state['Qe'], state['Qmu'], state['Q_phi'], state['Q_theta'],
        *state['alpha'], *state['beta'], *state['gamma'], *state['delta']
    ], dtype=np.float32)

def call_fortran(state, action):
    INVALID_REWARD = -100.0  # Reward standard per stati non validi

    # Costruisci il comando Fortran
    fortran_command = [
        "./LeLmLt_dqn",
        str(state['Qe']), str(state['Qmu']),
        str(state['Q_phi']), str(state['Q_theta'])
    ]
    fortran_command.extend(map(str, state['alpha']))
    fortran_command.extend(map(str, state['beta']))
    fortran_command.extend(map(str, state['gamma']))
    fortran_command.extend(map(str, state['delta']))
    fortran_command.append(str(action[0]))
    fortran_command.append(str(action[1]))

    try:
        # Esegui il programma Fortran con timeout
        process = subprocess.Popen(fortran_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        output, error = process.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        print("Fortran program timed out")
        return state, INVALID_REWARD  # Reward uniforme per timeout
    except Exception as e:
        print(f"Unexpected error running Fortran: {e}")
        return state, INVALID_REWARD  # Reward uniforme per errori generici

    if error:
        print(f"Fortran error: {error.decode()}")
        return state, INVALID_REWARD  # Reward uniforme per errori Fortran

    try:
        output_values = output.decode().strip().split()
        if len(output_values) != 27:
            print(f"Invalid output length: {len(output_values)}, expected 27")
            return state, INVALID_REWARD  # Reward uniforme per output non valido

        # Costruisci il nuovo stato
        new_state = {
            "Qe": int(output_values[0]),
            "Qmu": int(output_values[1]),
            "Q_phi": int(output_values[2]),
            "Q_theta": int(output_values[3]),
            "alpha": list(map(int, output_values[4:11])),
            "beta": list(map(int, output_values[11:18])),
            "gamma": list(map(int, output_values[18:22])),
            "delta": list(map(int, output_values[22:26])),
        }
        chi2 = float(output_values[26])
        
        if chi2 >= 1e4:  # Stato non valido
#            print(f"Invalid state: chi2 = {chi2} is too large")
            return new_state, INVALID_REWARD  # Reward uniforme per chi2 non valido
        else:
            # Calcolo del reward per stati validi
            reward = -np.log10(chi2 + 1) * 10  # Trasformazione logaritmica
            reward = np.clip(reward, -100.0, 0.0)  # Limita a [-100, 0]
            reward += 20.0  # Bonus per stato valido
            return new_state, reward

    except (ValueError, IndexError) as e:
        print(f"Parsing error in Fortran output: {e}")
        return state, INVALID_REWARD  # Reward uniforme per errori di parsing
def save_best_state(state, reward):
    values = [
        state['Qe'], state['Qmu'], state['Q_phi'], state['Q_theta'],
        *state['alpha'], *state['beta'], *state['gamma'], *state['delta']
    ]
    with open('best_state.txt', 'w') as f:
        f.write(f"Reward: {reward}\n")
        f.write(' '.join(map(str, values)))

def plot_training_metrics(agent, reward_history, save_path='training_metrics.png'):
    """
    Genera un grafico combinato per perdita e reward durante il training.
    
    Args:
        agent: DQNAgent con loss_history
        reward_history: Lista dei reward totali per episodio
        save_path: Percorso per salvare il grafico
    """
    # Crea una figura con due assi verticali
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Asse 1: Perdita (loss)
    ax1.set_xlabel('Training Step')
    ax1.set_ylabel('Loss (MSE)', color='tab:blue')
    ax1.plot(agent.loss_history, color='tab:blue', alpha=0.5, label='Loss')
    # Media mobile per la perdita
    if len(agent.loss_history) > 100:
        loss_moving_avg = np.convolve(agent.loss_history, np.ones(100)/100, mode='valid')
        ax1.plot(range(99, len(agent.loss_history)), loss_moving_avg, color='navy', label='Loss (Moving Avg)')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left')

    # Asse 2: Reward
    ax2 = ax1.twinx()  # Crea un secondo asse che condivide l'asse x
    ax2.set_ylabel('Reward Totale', color='tab:red')
    ax2.plot(range(len(reward_history)), reward_history, color='tab:red', alpha=0.5, label='Reward')
    # Media mobile per il reward
    if len(reward_history) > 10:
        reward_moving_avg = np.convolve(reward_history, np.ones(10)/10, mode='valid')
        ax2.plot(range(9, len(reward_history)), reward_moving_avg, color='darkred', label='Reward (Moving Avg)')
    ax2.tick_params(axis='y', labelcolor='tab:red')
    ax2.legend(loc='upper right')

    # Titolo e layout
    plt.title('Andamento di Loss e Reward durante il Training')
    fig.tight_layout()

def plot_training_metrics(agent, reward_history, save_path='training_metrics.png'):
    """
    Genera due grafici separati per la perdita (loss) e il reward durante il training.
    
    Args:
        agent: DQNAgent con loss_history
        reward_history: Lista dei reward totali per episodio
        save_path: Percorso o prefisso base per i file salvati
    """
    # Rimuovi estensione, se presente
    if save_path.endswith('.png'):
        save_prefix = save_path[:-4]
    else:
        save_prefix = save_path

    # ======== GRAFICO 1: LOSS ========
    plt.figure(figsize=(10, 6))
    plt.plot(agent.loss_history, color='tab:blue', alpha=0.5, label='Loss')
    if len(agent.loss_history) > 100:
        loss_moving_avg = np.convolve(agent.loss_history, np.ones(100)/100, mode='valid')
        plt.plot(range(99, len(agent.loss_history)), loss_moving_avg, color='navy', label='Loss (Moving Avg)')
    
    plt.xlabel('Training Step')
    plt.ylabel('Loss (MSE)')
    plt.title('Andamento della Loss durante il Training')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')

    # Salvataggio del grafico della loss
    loss_path = f'{save_prefix}_loss.png'
    plt.savefig(loss_path, dpi=300, bbox_inches='tight')
    plt.show()

    # ======== GRAFICO 2: REWARD ========
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(reward_history)), reward_history, color='tab:red', alpha=0.5, label='Reward')
    if len(reward_history) > 10:
        reward_moving_avg = np.convolve(reward_history, np.ones(10)/10, mode='valid')
        plt.plot(range(9, len(reward_history)), reward_moving_avg, color='darkred', label='Reward (Moving Avg)')
    
    plt.xlabel('Episodio')
    plt.ylabel('Reward Totale')
    plt.title('Andamento del Reward durante il Training')
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')

    # Salvataggio del grafico del reward
    reward_path = f'{save_prefix}_reward.png'
    plt.savefig(reward_path, dpi=300, bbox_inches='tight')
    plt.show()
#def plot_loss(agent):
#    plt.plot(agent.loss_history)
#    plt.xlabel('Training Step')
#    plt.ylabel('Loss (MSE)')
#    plt.title('DQN Training Loss')
#    plt.grid(True)
#    plt.savefig('dqn_loss.png')  # Salva il grafico
#    plt.show() 

# 4. Funzione principale di training
def train_dqn(max_episodes=1000, max_steps=200):
    actions = generate_actions()
    state_size = 26  # 4 (Q) + 7 (alpha) + 7 (beta) + 4 (gamma) + 4 (delta)
    action_size = len(actions)
    agent = DQNAgent(state_size, action_size)
    
    best_reward = -np.inf
    best_state = None
    reward_history = []
    
    for episode in range(max_episodes):
        state = generate_initial_state()
        state_array = state_to_array(state)
        episode_reward = 0
        
        for step in range(max_steps):
            action_idx = agent.act(state_array)
            action = actions[action_idx]
            new_state, reward = call_fortran(state, action)
            
            # Controlla se lo stato è non valido
            done = False
#            if reward == -100.0:  # Stato non valido
#                print(f"Episode {episode+1}, Step {step+1}: Invalid state detected, terminating episode")
#                done = False
#            elif step == max_steps - 1:  # Fine dei passi massimi
#                done = True
                
            new_state_array = state_to_array(new_state)
            
            agent.remember(state_array, action_idx, reward, new_state_array, done)
            agent.replay()
            
            state = new_state
            state_array = new_state_array
            episode_reward += reward
            
            if reward > best_reward:
                best_reward = reward
                best_state = state.copy()
                save_best_state(best_state, best_reward)
                
                


                
            if done:
                break  # Termina l'episodio se lo stato è non valido o max_steps è raggiunto
        
        reward_history.append(episode_reward)
        print(f"Episode {episode+1}/{max_episodes}, Reward: {episode_reward:.2f}, Best: {best_reward:.2f}, chi2: {10 ** ((20 - best_reward) / 10) - 1:.2f}, ε: {agent.epsilon:.3f}")
    
    return agent, best_state, best_reward, reward_history
if __name__ == "__main__":
    agent, best_state, best_reward, history = train_dqn()
    print(f"\nBest Reward: {best_reward}")
    print("Best State:")
    print(best_state)
#    plot_loss(agent)
    plot_training_metrics(agent, history, save_path='training_metrics.png')
    
    with open('loss_history.txt', 'w') as f:
         for i, loss in enumerate(agent.loss_history):
             f.write(f"{i},{loss}\n")
        
        
    # Salva il modello
    torch.save({
        'state_dict': agent.model.state_dict(),
        'optimizer': agent.optimizer.state_dict(),
        'epsilon': agent.epsilon,
        'reward_history': history
    }, 'dqn_model.pth')
    
    with open('reward_history.txt', 'w') as f:
        for i, reward in enumerate(history):
            f.write(f"{i},{reward}\n")
    
#import matplotlib.pyplot as plt

#plt.plot(history)
#plt.xlabel('Episodio')
#plt.ylabel('Reward Totale')
#plt.title('Andamento del Reward durante l\'apprendimento')
#plt.grid(True)
#plt.savefig('reward_plot.png')
#plt.show()
