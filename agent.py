import torch
import random
import numpy as np
from collections import deque
from game import SnakeGameAI, Direction, Point
from model import Linear_QNet, QTrainer
from helper import plot

DEFAULT_MAX_MEMORY = 100_000  # was 100_000
DEFAULT_BATCH_SIZE = 1000  # was 1000
DEFAULT_LR = 0.001
DEFAULT_GAMMA = 0.9  # discount rate was 0.9
DEFAULT_HIDDEN_SIZE = 256  # was 256


class Agent:

    def __init__(
            self,
            gamma: float = DEFAULT_GAMMA,
            max_memory: int = DEFAULT_MAX_MEMORY,
            batch_size: int = DEFAULT_BATCH_SIZE,
            lr: float = DEFAULT_LR,
            hidden_size: int = DEFAULT_HIDDEN_SIZE,
    ):
        self.n_games = 0
        self.epsilon = 0  # randomness
        self.gamma = gamma
        self.batch_size = batch_size
        self.memory = deque(maxlen=max_memory)  # popleft()
        self.model = Linear_QNet(11, hidden_size, 3)
        self.trainer = QTrainer(self.model, lr=lr, gamma=self.gamma)

    # python
    def get_state(self, game):
        from collections import deque as _deque

        head = game.snake[0]
        # determine block size (fallback to 20)
        block = getattr(game, "BLOCK_SIZE", None) or getattr(game, "block_size", None) or 20

        # create candidate points
        point_l = Point(head.x - block, head.y)
        point_r = Point(head.x + block, head.y)
        point_u = Point(head.x, head.y - block)
        point_d = Point(head.x, head.y + block)

        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        # try to detect board dimensions
        w = getattr(game, "w", None) or getattr(game, "width", None) or getattr(game, "WINDOW_WIDTH", None)
        h = getattr(game, "h", None) or getattr(game, "height", None) or getattr(game, "WINDOW_HEIGHT", None)
        # if not found, attempt to derive from game attributes or fall back to common 640x480
        if w is None or h is None:
            try:
                # some implementations store screen or display with size
                screen = getattr(game, "screen", None)
                if screen is not None:
                    w, h = screen.get_size()
            except Exception:
                pass
        if w is None or h is None:
            w, h = 640, 480

        # helper to run BFS and count reachable free cells from a start point
        def reachable_count(start_point, max_visit=10000):
            if game.is_collision(start_point):
                return 0
            start = (start_point.x, start_point.y)
            q = _deque([start])
            visited = {start}
            while q and len(visited) < max_visit:
                x, y = q.popleft()
                for nx, ny in ((x + block, y), (x - block, y), (x, y + block), (x, y - block)):
                    if (nx, ny) in visited:
                        continue
                    # check bounds
                    if not (0 <= nx < w and 0 <= ny < h):
                        continue
                    p = Point(nx, ny)
                    # skip if moving into collision
                    if game.is_collision(p):
                        continue
                    visited.add((nx, ny))
                    q.append((nx, ny))
            return len(visited)

        # direct collision checks (original)
        danger_straight_direct = (
                (dir_r and game.is_collision(point_r)) or
                (dir_l and game.is_collision(point_l)) or
                (dir_u and game.is_collision(point_u)) or
                (dir_d and game.is_collision(point_d))
        )
        danger_right_direct = (
                (dir_u and game.is_collision(point_r)) or
                (dir_d and game.is_collision(point_l)) or
                (dir_l and game.is_collision(point_u)) or
                (dir_r and game.is_collision(point_d))
        )
        danger_left_direct = (
                (dir_d and game.is_collision(point_r)) or
                (dir_u and game.is_collision(point_l)) or
                (dir_r and game.is_collision(point_u)) or
                (dir_l and game.is_collision(point_d))
        )

        # reachability counts
        reachable_current = reachable_count(head)
        # compute for the three candidate moves (straight, right, left) relative to current dir
        if dir_r:
            straight_pt, right_pt, left_pt = point_r, point_d, point_u
        elif dir_l:
            straight_pt, right_pt, left_pt = point_l, point_u, point_d
        elif dir_u:
            straight_pt, right_pt, left_pt = point_u, point_r, point_l
        else:  # dir_d
            straight_pt, right_pt, left_pt = point_d, point_l, point_r

        reachable_straight = reachable_count(straight_pt)
        reachable_right = reachable_count(right_pt)
        reachable_left = reachable_count(left_pt)

        # decide trap risk: if reachable area is much smaller than current, mark dangerous
        # use a conservative factor; if current reachable is zero, rely on direct collision only
        SAFE_RATIO = 0.45

        def is_trap(reachable_from_move):
            if reachable_from_move == 0:
                return True
            if reachable_current == 0:
                return False  # cannot compare, let direct collision decide
            return reachable_from_move < (reachable_current * SAFE_RATIO)

        danger_straight = danger_straight_direct or is_trap(reachable_straight)
        danger_right = danger_right_direct or is_trap(reachable_right)
        danger_left = danger_left_direct or is_trap(reachable_left)

        state = [
            # Danger straight
            danger_straight,

            # Danger right
            danger_right,

            # Danger left
            danger_left,

            # Move direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,

            # Food location
            game.food.x < game.head.x,  # food left
            game.food.x > game.head.x,  # food right
            game.food.y < game.head.y,  # food up
            game.food.y > game.head.y  # food down
        ]

        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))  # popleft if MAX_MEMORY is reached

    def train_long_memory(self):
        if len(self.memory) > self.batch_size:
            mini_sample = random.sample(self.memory, self.batch_size)  # list of tuples
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)
        # for state, action, reward, nexrt_state, done in mini_sample:
        #    self.trainer.train_step(state, action, reward, next_state, done)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        # random moves: tradeoff exploration / exploitation
        self.epsilon = 80 - self.n_games
        final_move = [0, 0, 0]
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1

        return final_move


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

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            plot(plot_scores, plot_mean_scores)


def run_experiments(configs, games_per_config=100, output_csv='experiment_results.csv'):
    import csv

    results = []
    for idx, cfg in enumerate(configs, start=1):
        name = cfg.get('name', f'config_{idx}')
        agent = Agent(
            gamma=cfg.get('gamma', DEFAULT_GAMMA),
            max_memory=cfg.get('max_memory', DEFAULT_MAX_MEMORY),
            batch_size=cfg.get('batch_size', DEFAULT_BATCH_SIZE),
            lr=cfg.get('lr', DEFAULT_LR),
            hidden_size=cfg.get('hidden_size', DEFAULT_HIDDEN_SIZE),
        )
        game = SnakeGameAI()
        scores = []
        record = 0
        total_score = 0

        for _ in range(games_per_config):
            done = False
            score = 0
            while not done:
                state_old = agent.get_state(game)
                final_move = agent.get_action(state_old)
                reward, done, score = game.play_step(final_move)
                state_new = agent.get_state(game)
                agent.train_short_memory(state_old, final_move, reward, state_new, done)
                agent.remember(state_old, final_move, reward, state_new, done)

            game.reset()
            agent.n_games += 1
            agent.train_long_memory()
            if score > record:
                record = score

            scores.append(score)
            total_score += score

        avg_score = total_score / games_per_config if games_per_config else 0
        results.append({
            'name': name,
            'gamma': cfg.get('gamma', DEFAULT_GAMMA),
            'max_memory': cfg.get('max_memory', DEFAULT_MAX_MEMORY),
            'batch_size': cfg.get('batch_size', DEFAULT_BATCH_SIZE),
            'lr': cfg.get('lr', DEFAULT_LR),
            'hidden_size': cfg.get('hidden_size', DEFAULT_HIDDEN_SIZE),
            'games': games_per_config,
            'high_score': record,
            'average_score': avg_score,
        })

        print(
            f"{name}: high_score={record}, average_score={avg_score:.2f} "
            f"(gamma={results[-1]['gamma']}, max_memory={results[-1]['max_memory']}, "
            f"batch_size={results[-1]['batch_size']}, lr={results[-1]['lr']}, "
            f"hidden_size={results[-1]['hidden_size']})"
        )

    with open(output_csv, 'w', newline='') as f:
        fieldnames = [
            'name',
            'gamma',
            'max_memory',
            'batch_size',
            'lr',
            'hidden_size',
            'games',
            'high_score',
            'average_score',
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved results to {output_csv}")


if __name__ == '__main__':
    RUN_EXPERIMENTS = False

    if RUN_EXPERIMENTS:
        experiment_configs = [
            {
                'name': 'baseline',
                'gamma': 0.9,
                'max_memory': 100_000,
                'batch_size': 1000,
                'lr': 0.001,
                'hidden_size': 256,
            },
            # Add more configs here to compare
        ]
        run_experiments(experiment_configs, games_per_config=100, output_csv='experiment_results.csv')
    else:
        train()
