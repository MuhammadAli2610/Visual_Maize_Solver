"""
8-Puzzle Solver - AI Lab Open Ended Lab
Course: CSC-202L - Artificial Intelligence Lab
UET Lahore, Department of Computer Science

Domain: 8-Puzzle (Sliding Tile Puzzle)
Algorithms: BFS, DFS, IDS, A* (Manhattan Distance Heuristic)

Initial State: Randomly scrambled puzzle
Goal State:    [1, 2, 3, 4, 5, 6, 7, 8, 0]  (0 = empty tile)
State Space:   All reachable arrangements of 9 tiles
"""

import pygame
import random
import time
from collections import deque
import heapq

# ─── WINDOW SETTINGS ──────────────────────────────────────────────────────────
WIDTH       = 900
HEIGHT      = 680
TILE_SIZE   = 110       # Size of each puzzle tile
GRID_OFFSET = (50, 120) # Top-left corner of puzzle grid on screen

# ─── ANIMATION ────────────────────────────────────────────────────────────────
STEP_DELAY  = 0.4       # Seconds between each move in solution animation

# ─── COLORS ───────────────────────────────────────────────────────────────────
BG          = (20,  20,  35)
TILE_BG     = (70,  90,  150)
TILE_HOVER  = (90,  120, 180)
EMPTY_BG    = (35,  35,  55)
TILE_TEXT   = (255, 255, 255)
GOAL_TILE   = (50,  180, 80)
TEXT_COLOR  = (230, 230, 230)
DIM         = (130, 130, 130)
YELLOW      = (255, 215, 0)
GREEN       = (50,  205, 50)
RED         = (220, 50,  50)
BLUE        = (100, 149, 237)
INFO_BG     = (28,  28,  48)
GRAY        = (160, 160, 160)
DARK        = (15,  15,  25)


# ──────────────────────────────────────────────────────────────────────────────
# PUZZLE LOGIC
# State = tuple of 9 integers, 0 = blank tile
# Goal  = (1, 2, 3, 4, 5, 6, 7, 8, 0)
# ──────────────────────────────────────────────────────────────────────────────
GOAL_STATE = (1, 2, 3, 4, 5, 6, 7, 8, 0)

def get_neighbors(state):
    """
    Return list of states reachable by moving the blank tile (0).
    Blank can move: UP, DOWN, LEFT, RIGHT.
    State space = all valid 9-tile arrangements.
    """
    neighbors = []
    idx = state.index(0)    # Find blank tile position
    row, col = idx // 3, idx % 3

    moves = []
    if row > 0: moves.append(-3)   # Move blank UP
    if row < 2: moves.append(3)    # Move blank DOWN
    if col > 0: moves.append(-1)   # Move blank LEFT
    if col < 2: moves.append(1)    # Move blank RIGHT

    for move in moves:
        new_idx = idx + move
        lst = list(state)
        lst[idx], lst[new_idx] = lst[new_idx], lst[idx]
        neighbors.append(tuple(lst))

    return neighbors


def is_solvable(state):
    """
    Check if a puzzle state is solvable.
    A puzzle is solvable if number of inversions is even.
    """
    tiles = [t for t in state if t != 0]
    inversions = 0
    for i in range(len(tiles)):
        for j in range(i + 1, len(tiles)):
            if tiles[i] > tiles[j]:
                inversions += 1
    return inversions % 2 == 0


def generate_puzzle(difficulty=20):
    """
    Generate a solvable random puzzle by making random moves from goal state.
    difficulty = number of random moves (more = harder)
    """
    state = list(GOAL_STATE)
    for _ in range(difficulty):
        neighbors = get_neighbors(tuple(state))
        state = list(random.choice(neighbors))
    return tuple(state)


def reconstruct_path(came_from, start, goal):
    """Trace back from goal to start to get full solution path."""
    path = []
    current = goal
    while current != start:
        path.append(current)
        current = came_from[current]
    path.append(start)
    path.reverse()
    return path


# ──────────────────────────────────────────────────────────────────────────────
# HEURISTIC — Manhattan Distance
# h(n) = sum of Manhattan distances of each tile from its goal position
# ──────────────────────────────────────────────────────────────────────────────
def manhattan_distance(state):
    """
    Calculate Manhattan distance heuristic for A*.
    For each tile, calculate how many steps it is from its goal position.
    h(n) = total steps all tiles need to reach goal positions.
    """
    distance = 0
    for i, tile in enumerate(state):
        if tile == 0:
            continue   # Skip blank tile
        # Current position
        cur_row, cur_col = i // 3, i % 3
        # Goal position of this tile
        goal_idx = GOAL_STATE.index(tile)
        goal_row, goal_col = goal_idx // 3, goal_idx % 3
        # Manhattan distance = |row diff| + |col diff|
        distance += abs(cur_row - goal_row) + abs(cur_col - goal_col)
    return distance


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITHM 1: BFS (Breadth First Search)
# Data Structure: Queue (FIFO)
# Guarantees shortest path (optimal)
# ──────────────────────────────────────────────────────────────────────────────
def bfs(start):
    """
    BFS explores states level by level using a Queue (FIFO).
    Guarantees shortest solution path.
    Initial state = scrambled puzzle
    Goal state    = (1,2,3,4,5,6,7,8,0)
    """
    if start == GOAL_STATE:
        return [start], 0, 0.0

    queue     = deque([start])
    visited   = set([start])
    came_from = {start: None}
    nodes     = 0
    t0        = time.time()

    while queue:
        current = queue.popleft()
        nodes  += 1

        for neighbor in get_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                came_from[neighbor] = current
                if neighbor == GOAL_STATE:
                    path = reconstruct_path(came_from, start, GOAL_STATE)
                    return path, nodes, time.time() - t0
                queue.append(neighbor)

    return None, nodes, time.time() - t0


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITHM 2: DFS (Depth First Search)
# Data Structure: Stack (LIFO)
# Does NOT guarantee shortest path
# ──────────────────────────────────────────────────────────────────────────────
def dfs(start, max_depth=30):
    """
    DFS explores as deep as possible using a Stack (LIFO).
    Limited to max_depth to prevent infinite loops.
    Does not guarantee shortest path.
    """
    if start == GOAL_STATE:
        return [start], 0, 0.0

    stack     = [(start, [start])]
    visited   = set([start])
    nodes     = 0
    t0        = time.time()

    while stack:
        current, path = stack.pop()
        nodes += 1

        if current == GOAL_STATE:
            return path, nodes, time.time() - t0

        if len(path) >= max_depth:
            continue   # Depth limit reached

        for neighbor in get_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                stack.append((neighbor, path + [neighbor]))

    return None, nodes, time.time() - t0


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITHM 3: IDS (Iterative Deepening Search)
# Combines BFS completeness + DFS memory efficiency
# Calls DLS repeatedly with increasing depth limits
# ──────────────────────────────────────────────────────────────────────────────
def ids(start):
    """
    IDS calls DLS with increasing depth limits (0, 1, 2, ...).
    Complete like BFS, memory efficient like DFS.
    Each restart = backtrack at depth level.
    """
    if start == GOAL_STATE:
        return [start], 0, 0.0

    total_nodes = 0
    t0          = time.time()

    for depth_limit in range(0, 200):
        # DLS — Depth Limited Search
        stack   = [(start, [start])]
        visited = set()
        found   = False

        while stack:
            current, path = stack.pop()
            total_nodes  += 1

            if current in visited:
                continue
            visited.add(current)

            if current == GOAL_STATE:
                return path, total_nodes, time.time() - t0

            if len(path) < depth_limit:
                for neighbor in get_neighbors(current):
                    if neighbor not in visited:
                        stack.append((neighbor, path + [neighbor]))

    return None, total_nodes, time.time() - t0


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITHM 4: A* Search
# Data Structure: Priority Queue (min-heap)
# Heuristic: Manhattan Distance
# f(n) = g(n) + h(n)
# g(n) = cost from start, h(n) = Manhattan distance to goal
# ──────────────────────────────────────────────────────────────────────────────
def astar(start):
    """
    A* uses Priority Queue ordered by f(n) = g(n) + h(n).
    Manhattan distance heuristic guides search toward goal.
    Guarantees optimal solution path.
    """
    if start == GOAL_STATE:
        return [start], 0, 0.0

    h         = manhattan_distance(start)
    heap      = [(h, 0, start)]   # (f, g, state)
    came_from = {start: None}
    g_cost    = {start: 0}
    visited   = set()
    nodes     = 0
    t0        = time.time()

    while heap:
        f, g, current = heapq.heappop(heap)

        if current in visited:
            continue
        visited.add(current)
        nodes += 1

        if current == GOAL_STATE:
            path = reconstruct_path(came_from, start, GOAL_STATE)
            return path, nodes, time.time() - t0

        for neighbor in get_neighbors(current):
            if neighbor not in visited:
                new_g = g + 1
                if neighbor not in g_cost or new_g < g_cost[neighbor]:
                    g_cost[neighbor]   = new_g
                    h_val              = manhattan_distance(neighbor)
                    came_from[neighbor] = current
                    heapq.heappush(heap, (new_g + h_val, new_g, neighbor))

    return None, nodes, time.time() - t0


# ──────────────────────────────────────────────────────────────────────────────
# PYGAME DRAWING
# ──────────────────────────────────────────────────────────────────────────────
def draw_puzzle(screen, state, offset, highlight_tiles=None, title="", small=False):
    """
    Draw a 3x3 puzzle grid at given offset.
    highlight_tiles = set of tile numbers to highlight green (goal tiles)
    small = draw smaller version for side panel
    """
    ts = TILE_SIZE if not small else 60
    fonts = pygame.font.SysFont("Arial", 36 if not small else 22, bold=True)

    for i, tile in enumerate(state):
        row, col  = i // 3, i % 3
        x = offset[0] + col * (ts + 4)
        y = offset[1] + row * (ts + 4)

        if tile == 0:
            pygame.draw.rect(screen, EMPTY_BG, (x, y, ts, ts), border_radius=8)
        else:
            # Check if tile is in correct position
            is_correct = (state[i] == GOAL_STATE[i])
            color = GOAL_TILE if is_correct else TILE_BG
            pygame.draw.rect(screen, color, (x, y, ts, ts), border_radius=8)
            pygame.draw.rect(screen, (255,255,255,30), (x, y, ts, ts), 2, border_radius=8)

            # Draw tile number
            txt = fonts.render(str(tile), True, TILE_TEXT)
            screen.blit(txt, (x + ts//2 - txt.get_width()//2,
                              y + ts//2 - txt.get_height()//2))

    # Title above puzzle
    if title:
        ft = pygame.font.SysFont("Arial", 16, bold=True)
        t  = ft.render(title, True, DIM)
        screen.blit(t, (offset[0], offset[1] - 22))


def draw_info_bar(screen, text1, text2="", text3=""):
    """Draw info bar at bottom of screen."""
    bar_y = HEIGHT - 70
    pygame.draw.rect(screen, INFO_BG, (0, bar_y, WIDTH, 70))
    pygame.draw.line(screen, GRAY, (0, bar_y), (WIDTH, bar_y), 1)

    f1 = pygame.font.SysFont("Arial", 20, bold=True)
    f2 = pygame.font.SysFont("Arial", 15)

    screen.blit(f1.render(text1, True, YELLOW), (15, bar_y + 8))
    if text2:
        screen.blit(f2.render(text2, True, TEXT_COLOR), (15, bar_y + 34))
    if text3:
        screen.blit(f2.render(text3, True, DIM), (15, bar_y + 52))


def draw_header(screen, title, subtitle=""):
    """Draw header at top of screen."""
    pygame.draw.rect(screen, INFO_BG, (0, 0, WIDTH, 80))
    pygame.draw.line(screen, GRAY, (0, 80), (WIDTH, 80), 1)

    f1 = pygame.font.SysFont("Arial", 24, bold=True)
    f2 = pygame.font.SysFont("Arial", 15)

    t1 = f1.render(title, True, YELLOW)
    screen.blit(t1, (WIDTH//2 - t1.get_width()//2, 12))
    if subtitle:
        t2 = f2.render(subtitle, True, DIM)
        screen.blit(t2, (WIDTH//2 - t2.get_width()//2, 48))


# ──────────────────────────────────────────────────────────────────────────────
# ANIMATE SOLUTION
# Shows puzzle solving step by step for each algorithm
# ──────────────────────────────────────────────────────────────────────────────
def animate_solution(screen, algo_name, path, nodes, cost, elapsed, start_state):
    """
    Animate the solution path step by step.
    Shows each move with the puzzle updating in real time.
    """
    if path is None:
        # No solution found screen
        screen.fill(BG)
        draw_header(screen, f"{algo_name} — No Solution Found",
                    "This puzzle may be too deep for this algorithm")
        draw_info_bar(screen, f"Nodes Explored: {nodes}",
                      f"Time: {elapsed*1000:.4f}ms",
                      "Press SPACE to continue")
        pygame.display.flip()
        wait_for_space(screen)
        return

    step = 0
    running = True
    paused  = False

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    if step >= len(path) - 1:
                        running = False
                    else:
                        paused = not paused
                if event.key == pygame.K_RIGHT and paused:
                    step = min(step + 1, len(path) - 1)

        if not paused and step < len(path) - 1:
            step += 1
            time.sleep(STEP_DELAY)

        screen.fill(BG)

        # Header
        draw_header(screen, f"Running: {algo_name}",
                    "CSC-202L AI Lab | UET Lahore")

        # Current puzzle state (big, center)
        current_state = path[step]
        cx = WIDTH // 2 - (TILE_SIZE * 3 + 8) // 2
        draw_puzzle(screen, current_state, (cx, 110))

        # Start state (small, left)
        draw_puzzle(screen, start_state, (30, 130), small=True,
                    title="Initial State")

        # Goal state (small, right)
        draw_puzzle(screen, GOAL_STATE, (WIDTH - 220, 130), small=True,
                    title="Goal State")

        # Progress bar
        progress = step / max(len(path) - 1, 1)
        bar_w    = WIDTH - 100
        pygame.draw.rect(screen, (50, 50, 70), (50, 95, bar_w, 8), border_radius=4)
        pygame.draw.rect(screen, GREEN, (50, 95, int(bar_w * progress), 8), border_radius=4)

        # Info bar
        done = step == len(path) - 1
        line1 = f"{algo_name}   |   Step: {step}/{len(path)-1}   |   Nodes Explored: {nodes}   |   Path Cost: {cost}   |   Time: {elapsed*1000:.4f}ms"
        line2 = "SPACE = Pause/Resume   |   → = Next step (when paused)"
        line3 = "Press SPACE to continue to next algorithm" if done else ""
        draw_info_bar(screen, line1, line2, line3)

        # Heuristic display for A*
        if "A*" in algo_name:
            h = manhattan_distance(current_state)
            g = step
            f = g + h
            fh = pygame.font.SysFont("Arial", 15)
            hx = cx
            hy = 110 + 3 * (TILE_SIZE + 4) + 8
            screen.blit(fh.render(
                f"g(n)={g} (moves taken)   h(n)={h} (Manhattan dist)   f(n)={f} (g+h)",
                True, (150, 220, 255)), (hx, hy))

        pygame.display.flip()

        if done and not paused:
            time.sleep(0.5)
            running = False

    wait_for_space(screen)


def wait_for_space(screen):
    """Wait for SPACE key press."""
    font = pygame.font.SysFont("Arial", 18)
    txt  = font.render("Press SPACE to continue...", True, YELLOW)
    screen.blit(txt, (WIDTH//2 - txt.get_width()//2, HEIGHT - 30))
    pygame.display.flip()

    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                waiting = False


# ──────────────────────────────────────────────────────────────────────────────
# SOLVING SCREEN — shows "Solving..." while algorithm runs
# ──────────────────────────────────────────────────────────────────────────────
def show_solving_screen(screen, algo_name, state):
    """Show a loading screen while algorithm computes solution."""
    screen.fill(BG)
    draw_header(screen, f"Solving with {algo_name}...",
                "Please wait — computing solution path")

    cx = WIDTH//2 - (TILE_SIZE * 3 + 8)//2
    draw_puzzle(screen, state, (cx, 150))

    font = pygame.font.SysFont("Arial", 20)
    msg  = font.render("Computing... this may take a moment for IDS", True, DIM)
    screen.blit(msg, (WIDTH//2 - msg.get_width()//2, HEIGHT - 90))

    pygame.display.flip()


# ──────────────────────────────────────────────────────────────────────────────
# COMPARISON TABLE — Terminal
# ──────────────────────────────────────────────────────────────────────────────
def print_comparison_table(results):
    print("\n" + "=" * 70)
    print("              ALGORITHM COMPARISON TABLE")
    print("=" * 70)
    print(f"{'Algorithm':<14} {'Nodes Explored':>16} {'Path Cost':>11} {'Time (ms)':>12}")
    print("-" * 70)
    for algo, res in results.items():
        cost = res["cost"] if res["found"] else "N/A"
        print(f"{algo:<14} {res['nodes']:>16} {str(cost):>11} {res['time']*1000:>11.4f}ms")
    print("=" * 70)
    print("\nKey Insights:")
    print("  BFS  — Guarantees shortest path, uses Queue (FIFO)")
    print("  DFS  — Fast but may not find shortest, uses Stack (LIFO)")
    print("  IDS  — Complete like BFS, memory efficient like DFS")
    print("  A*   — Optimal + efficient, uses Priority Queue + Manhattan heuristic")
    print("=" * 70 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# COMPARISON TABLE — On Screen
# ──────────────────────────────────────────────────────────────────────────────
def show_table_screen(screen, results, start_state):
    screen.fill(BG)
    draw_header(screen, "ALGORITHM COMPARISON TABLE",
                "CSC-202L AI Lab | UET Lahore | 8-Puzzle Solver")

    # Show initial and goal state small on sides
    draw_puzzle(screen, start_state, (30, 110), small=True, title="Initial State")
    draw_puzzle(screen, GOAL_STATE,  (WIDTH-220, 110), small=True, title="Goal State")

    font_h = pygame.font.SysFont("Arial", 16, bold=True)
    font_r = pygame.font.SysFont("Arial", 16)
    font_s = pygame.font.SysFont("Arial", 14)

    col_x   = [230, 400, 540, 660, 790]
    headers = ["Algorithm", "Nodes Explored", "Path Cost", "Time (ms)", "Found"]
    y = 115

    for i, h in enumerate(headers):
        screen.blit(font_h.render(h, True, (180, 180, 255)), (col_x[i], y))
    pygame.draw.line(screen, GRAY, (220, y+24), (WIDTH-20, y+24), 1)
    y += 38

    colors = {"BFS": BLUE, "DFS": GREEN, "IDS": RED, "A*": YELLOW}
    for algo, res in results.items():
        cost  = str(res["cost"]) if res["found"] else "N/A"
        found = "YES" if res["found"] else "NO"
        row   = [algo, str(res["nodes"]), cost,
                 f"{res['time']*1000:.4f}", found]
        c = colors.get(algo, TEXT_COLOR)
        for i, val in enumerate(row):
            clr = c if i == 0 else TEXT_COLOR
            screen.blit(font_r.render(val, True, clr), (col_x[i], y))
        y += 34

    # Insights
    y += 10
    pygame.draw.line(screen, GRAY, (220, y), (WIDTH-20, y), 1)
    y += 12
    insights = [
        "BFS  — Level by level exploration, Queue (FIFO), guaranteed shortest path",
        "DFS  — Deep exploration first, Stack (LIFO), not guaranteed shortest path",
        "IDS  — Restarts at each depth level, complete like BFS, memory like DFS",
        "A*   — Heuristic guided, Priority Queue + Manhattan Distance, optimal",
    ]
    for line in insights:
        screen.blit(font_s.render(line, True, DIM), (225, y))
        y += 20

    # Footer
    footer = font_s.render("Press R = New Puzzle & Restart  |  Any other key = Exit", True, YELLOW)
    screen.blit(footer, (WIDTH//2 - footer.get_width()//2, HEIGHT - 30))

    pygame.display.flip()

    waiting = True
    restart = False
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    restart = True
                waiting = False
    return restart


# ──────────────────────────────────────────────────────────────────────────────
# BAR CHART — Pygame drawn, log scale
# ──────────────────────────────────────────────────────────────────────────────
def show_bar_chart(screen, results):
    import math
    screen.fill(BG)
    draw_header(screen, "ALGORITHM COMPARISON — BAR CHART (Log Scale)",
                "CSC-202L AI Lab | UET Lahore")

    algos      = list(results.keys())
    bar_colors = [BLUE, GREEN, RED, YELLOW]

    metrics = [
        ("Nodes Explored", [results[a]["nodes"]      for a in algos]),
        ("Path Cost",      [results[a]["cost"] or 0  for a in algos]),
        ("Time (ms)",      [results[a]["time"]*1000  for a in algos]),
    ]

    chart_top    = 90
    chart_bottom = HEIGHT - 90
    chart_h      = chart_bottom - chart_top
    section_w    = WIDTH // 3
    bar_w        = 36
    bar_gap      = 10

    def log_s(v):
        return math.log10(v + 1)

    font_lbl = pygame.font.SysFont("Arial", 14, bold=True)
    font_val = pygame.font.SysFont("Arial", 11)
    font_alg = pygame.font.SysFont("Arial", 12)

    for ci, (metric, values) in enumerate(metrics):
        sec_x    = ci * section_w
        log_vals = [log_s(v) for v in values]
        max_log  = max(log_vals) if max(log_vals) > 0 else 1
        total_w  = len(algos) * bar_w + (len(algos)-1) * bar_gap
        start_x  = sec_x + (section_w - total_w) // 2

        lbl = font_lbl.render(metric, True, YELLOW)
        screen.blit(lbl, (sec_x + section_w//2 - lbl.get_width()//2, chart_top - 18))

        for bi, (algo, raw, lv, color) in enumerate(zip(algos, values, log_vals, bar_colors)):
            bar_h = int((lv / max_log) * (chart_h * 0.78))
            bar_h = max(bar_h, 6)
            bx = start_x + bi * (bar_w + bar_gap)
            by = chart_bottom - bar_h

            pygame.draw.rect(screen, color, (bx, by, bar_w, bar_h))
            pygame.draw.rect(screen, GRAY,  (bx, by, bar_w, bar_h), 1)

            if metric == "Time (ms)":
                val_str = f"{raw:.2f}"
            else:
                val_str = str(int(raw))
            vs = font_val.render(val_str, True, TEXT_COLOR)
            screen.blit(vs, (bx + bar_w//2 - vs.get_width()//2, by - 14))

            ns = font_alg.render(algo, True, color)
            screen.blit(ns, (bx + bar_w//2 - ns.get_width()//2, chart_bottom + 5))

        if ci < 2:
            pygame.draw.line(screen, (50,50,70),
                             (sec_x+section_w, chart_top-20),
                             (sec_x+section_w, chart_bottom), 1)

    pygame.draw.line(screen, GRAY, (10, chart_bottom), (WIDTH-10, chart_bottom), 2)

    note = pygame.font.SysFont("Arial", 12).render(
        "* Log scale used — actual values shown on top of bars", True, DIM)
    screen.blit(note, (WIDTH//2 - note.get_width()//2, chart_bottom + 26))

    footer = pygame.font.SysFont("Arial", 13).render(
        "Press R = New Puzzle  |  Any other key = Exit", True, YELLOW)
    screen.blit(footer, (WIDTH//2 - footer.get_width()//2, HEIGHT - 20))

    pygame.display.flip()

    waiting = True
    restart = False
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    restart = True
                waiting = False
    return restart


# ──────────────────────────────────────────────────────────────────────────────
# INTRO SCREEN — shows puzzle before solving
# ──────────────────────────────────────────────────────────────────────────────
def show_intro(screen, state):
    """Show the puzzle and wait for user to start."""
    screen.fill(BG)
    draw_header(screen, "8-Puzzle Solver — AI Lab CSC-202L",
                "UET Lahore | Department of Computer Science")

    font = pygame.font.SysFont("Arial", 16)
    font_big = pygame.font.SysFont("Arial", 20, bold=True)

    # Initial state (left)
    draw_puzzle(screen, state, (120, 150), title="")
    t = font_big.render("Initial State", True, RED)
    screen.blit(t, (120 + (TILE_SIZE*3+8)//2 - t.get_width()//2, 130))

    # Arrow
    arr = pygame.font.SysFont("Arial", 40).render("→", True, YELLOW)
    screen.blit(arr, (WIDTH//2 - arr.get_width()//2, 220))

    # Goal state (right)
    draw_puzzle(screen, GOAL_STATE, (WIDTH-120-(TILE_SIZE*3+8), 150), title="")
    t2 = font_big.render("Goal State", True, GREEN)
    screen.blit(t2, (WIDTH-120-(TILE_SIZE*3+8) + (TILE_SIZE*3+8)//2 - t2.get_width()//2, 130))

    # Info
    info = [
        "State Space: All reachable 8-puzzle configurations",
        "Heuristic  : Manhattan Distance (for A*)",
        "Algorithms : BFS → DFS → IDS → A*",
        "",
        "Press SPACE to start solving!"
    ]
    y = 490
    for line in info:
        color = YELLOW if "SPACE" in line else TEXT_COLOR
        s = font.render(line, True, color)
        screen.blit(s, (WIDTH//2 - s.get_width()//2, y))
        y += 26

    # Manhattan hint for A*
    h = manhattan_distance(state)
    mh = font.render(f"Manhattan Distance of initial state from goal: h(n) = {h}", True, BLUE)
    screen.blit(mh, (WIDTH//2 - mh.get_width()//2, 460))

    pygame.display.flip()
    wait_for_space(screen)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def run_all(screen):
    """Run all 4 algorithms on same puzzle. Returns True if restart."""

    # Generate solvable puzzle
    start_state = generate_puzzle(difficulty=25)

    print("\n" + "=" * 60)
    print("  8-Puzzle Solver — CSC-202L AI Lab")
    print("  UET Lahore | Department of Computer Science")
    print("=" * 60)
    print(f"  Initial State : {start_state}")
    print(f"  Goal State    : {GOAL_STATE}")
    print(f"  Manhattan h(n): {manhattan_distance(start_state)}")
    print("  State Space   : All reachable 8-puzzle configurations")
    print("=" * 60 + "\n")

    # Show intro
    show_intro(screen, start_state)

    results = {}

    # ── BFS ───────────────────────────────────────────────────────────────
    print("Running BFS...")
    show_solving_screen(screen, "BFS (Queue - FIFO)", start_state)
    path, nodes, elapsed = bfs(start_state)
    results["BFS"] = {"path": path, "nodes": nodes, "time": elapsed,
                      "cost": len(path)-1 if path else 0, "found": path is not None}
    print(f"  BFS: nodes={nodes}, cost={results['BFS']['cost']}, time={elapsed*1000:.4f}ms")
    animate_solution(screen, "BFS  (Queue - FIFO)", path, nodes,
                     results["BFS"]["cost"], elapsed, start_state)

    # ── DFS ───────────────────────────────────────────────────────────────
    print("Running DFS...")
    show_solving_screen(screen, "DFS (Stack - LIFO)", start_state)
    path, nodes, elapsed = dfs(start_state)
    results["DFS"] = {"path": path, "nodes": nodes, "time": elapsed,
                      "cost": len(path)-1 if path else 0, "found": path is not None}
    print(f"  DFS: nodes={nodes}, cost={results['DFS']['cost']}, time={elapsed*1000:.4f}ms")
    animate_solution(screen, "DFS  (Stack - LIFO)", path, nodes,
                     results["DFS"]["cost"], elapsed, start_state)

    # ── IDS ───────────────────────────────────────────────────────────────
    print("Running IDS...")
    show_solving_screen(screen, "IDS (Iterative Deepening)", start_state)
    path, nodes, elapsed = ids(start_state)
    results["IDS"] = {"path": path, "nodes": nodes, "time": elapsed,
                      "cost": len(path)-1 if path else 0, "found": path is not None}
    print(f"  IDS: nodes={nodes}, cost={results['IDS']['cost']}, time={elapsed*1000:.4f}ms")
    animate_solution(screen, "IDS  (Iterative Deepening)", path, nodes,
                     results["IDS"]["cost"], elapsed, start_state)

    # ── A* ────────────────────────────────────────────────────────────────
    print("Running A*...")
    show_solving_screen(screen, "A* (Priority Queue + Manhattan)", start_state)
    path, nodes, elapsed = astar(start_state)
    results["A*"] = {"path": path, "nodes": nodes, "time": elapsed,
                     "cost": len(path)-1 if path else 0, "found": path is not None}
    print(f"  A*: nodes={nodes}, cost={results['A*']['cost']}, time={elapsed*1000:.4f}ms")
    animate_solution(screen, "A*  (Priority Queue + Manhattan Heuristic)", path, nodes,
                     results["A*"]["cost"], elapsed, start_state)

    # ── Results ───────────────────────────────────────────────────────────
    print_comparison_table(results)
    restart = show_table_screen(screen, results, start_state)
    if not restart:
        restart = show_bar_chart(screen, results)
    return restart


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("8-Puzzle Solver — CSC-202L AI Lab | UET Lahore")

    while True:
        if not run_all(screen):
            break

    pygame.quit()
    print("Program finished. Goodbye!")


if __name__ == "__main__":
    main()