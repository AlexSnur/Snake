#install stuff i need

import pygame
import time
import random

# Initialize Pygame
pygame.init()

# reset function
# rewards
# play(action) -> direction
# game_iteration
# is_collision

# Screen dimensions
width, height = 360, 240
game_window = pygame.display.set_mode((width, height))
pygame.display.set_caption("Snake Game")

# Colors
black = (0, 0, 0)
white = (255, 255, 255)
red = (255, 0, 0)
green = (0, 255, 0)

# Snake settings
snake_block = 10
snake_speed = 15

clock = pygame.time.Clock()

# Display score
def show_score(score):
    font = pygame.font.SysFont('times new roman', 20)
    value = font.render(f"Score: {score}", True, white)
    game_window.blit(value, [10, 10])

# Main game loop
def game_loop():
    game_over = False
    x, y = width // 2, height // 2
    x_change, y_change = 0, 0

    snake_body = []
    snake_length = 1

    food_x = round(random.randrange(0, width - snake_block) / 10.0) * 10.0
    food_y = round(random.randrange(0, height - snake_block) / 10.0) * 10.0

    while not game_over:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                game_over = True
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT and x_change == 0:
                    x_change, y_change = -snake_block, 0
                elif event.key == pygame.K_RIGHT and x_change == 0:
                    x_change, y_change = snake_block, 0
                elif event.key == pygame.K_UP and y_change == 0:
                    x_change, y_change = 0, -snake_block
                elif event.key == pygame.K_DOWN and y_change == 0:
                    x_change, y_change = 0, snake_block

        # Boundary collision check
        if x >= width or x < 0 or y >= height or y < 0:
            game_over = True

        x += x_change
        y += y_change

        game_window.fill(black)
        pygame.draw.rect(game_window, red, [food_x, food_y, snake_block, snake_block])

        # Update snake body
        snake_head = [x, y]
        snake_body.append(snake_head)
        if len(snake_body) > snake_length:
            del snake_body[0]

        # Check self-collision
        for block in snake_body[:-1]:
            if block == snake_head:
                game_over = True

        for segment in snake_body:
            pygame.draw.rect(game_window, green, [segment[0], segment[1], snake_block, snake_block])

        # Check food collision
        if x == food_x and y == food_y:
            food_x = round(random.randrange(0, width - snake_block) / 10.0) * 10.0
            food_y = round(random.randrange(0, height - snake_block) / 10.0) * 10.0
            snake_length += 1

        show_score(snake_length - 1)
        pygame.display.update()
        clock.tick(snake_speed)

    time.sleep(2)
    pygame.quit()

game_loop()