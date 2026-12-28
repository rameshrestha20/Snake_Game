from agent import Agent
from snake_game import SnakeGameAI
import matplotlib.pyplot as plt
from IPython.display import clear_output
import time

def train():
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    agent = Agent()
    game = SnakeGameAI()
    
    while True:
        # get old state
        state_old = agent.get_state(game)

        # get move
        final_move = agent.get_action(state_old)

        # perform move and get new state
        reward, done, score = game.play_step(final_move)
        state_new = agent.get_state(game)

        # train short memory
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        # remember
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            # train long memory, plot result
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                agent.model.save()

            print('Game', agent.n_games, 'Score', score, 'Record:', record)

            # Plotting
            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            
            clear_output(wait=True)
            plt.figure(figsize=(10, 5))
            plt.plot(plot_scores, label='Score')
            plt.plot(plot_mean_scores, label='Mean Score')
            plt.legend()
            plt.title(f'Training Progress (Record: {record})')
            plt.xlabel('Games')
            plt.ylabel('Score')
            plt.show()
            
            time.sleep(0.1)

if __name__ == '__main__':
    train()