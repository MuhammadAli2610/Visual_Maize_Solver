"""
Visual Maze Solver - AI Lab Open Ended Lab
Course: CSC-202L - Artificial Intelligence Lab
UET Lahore, Department of Computer Science

Algorithms: BFS, DFS, IDS, A*
Domain: Maze Solver using Pygame
"""

import pygame
import random
import time
from collections import deque
import heapq

# Fixed seed — ensures same maze every run for report consistency
random.seed(25)

# ─── WINDOW & GRID SETTINGS ───────────────────────────────────────────────────
COLS = 31
ROWS = 31
CELL_SIZE = 24
WIDTH  = COLS * CELL_SIZE
HEIGHT = ROWS * CELL_SIZE + 120

# ─── ANIMATION DELAYS ─────────────────────────────────────────────────────────
BFS_DELAY   = 0.03
DFS_DELAY   = 0.03
IDS_DELAY   = 0.001
ASTAR_DELAY = 0.03

speed     = [0.03]
IDS_speed = [0.001]
paused    = [False]   # Toggle pause with SPACE key

# ─── COLORS ───────────────────────────────────────────────────────────────────
WHITE      = (255, 255, 255)
BLACK      = (30,  30,  30)
BLUE       = (100, 149, 237)
GREEN      = (50,  205, 50)
RED        = (220, 50,  50)
YELLOW     = (255, 215, 0)
GRAY       = (180, 180, 180)
DARK       = (20,  20,  20)
INFO_BG    = (30,  30,  45)
TEXT_COLOR = (240, 240, 240)
DIM_TEXT   = (150, 150, 150)


def handle_events(is_ids=False):
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit(); exit()
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                paused[0] = not paused[0]   # Toggle pause/resume
            if event.key == pygame.K_UP:
                if is_ids:
                    IDS_speed[0] = min(IDS_speed[0] + 0.005, 0.1)
                else:
                    speed[0] = min(speed[0] + 0.01, 0.2)
            if event.key == pygame.K_DOWN:
                if is_ids:
                    IDS_speed[0] = max(IDS_speed[0] - 0.0005, 0.0)
                else:
                    speed[0] = max(speed[0] - 0.01, 0.0)


def wait_if_paused(screen, grid, shown, start, goal, algo_name, nodes, backtracks):
    """Freeze animation while paused. Show PAUSED text until SPACE pressed again."""
    while paused[0]:
        screen.fill(DARK)
        path_set = set()
        for r in range(ROWS):
            for c in range(COLS):
                x = c * CELL_SIZE
                y = r * CELL_SIZE
                if (r, c) == start:       color = RED
                elif (r, c) == goal:      color = YELLOW
                elif (r, c) in shown:     color = BLUE
                elif grid[r][c] == 1:     color = BLACK
                else:                     color = WHITE
                pygame.draw.rect(screen, color, (x, y, CELL_SIZE, CELL_SIZE))
                pygame.draw.rect(screen, GRAY,  (x, y, CELL_SIZE, CELL_SIZE), 1)

        bar_y = ROWS * CELL_SIZE
        pygame.draw.rect(screen, INFO_BG, (0, bar_y, WIDTH, 120))
        pygame.draw.line(screen, GRAY, (0, bar_y), (WIDTH, bar_y), 1)

        font_big  = pygame.font.SysFont("Arial", 26, bold=True)
        font_info = pygame.font.SysFont("Arial", 17)

        screen.blit(font_big.render(f"⏸ PAUSED: {algo_name}  — Press SPACE to Resume", True, (255, 100, 100)),
                    (10, bar_y + 8))
        screen.blit(font_info.render(f"Nodes Explored: {nodes}   |   Backtracks: {backtracks}", True, TEXT_COLOR),
                    (10, bar_y + 42))
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                paused[0] = False
        pygame.time.wait(50)


def speed_label(is_ids=False):
    d = IDS_speed[0] if is_ids else speed[0]
    if d == 0:        return "MAX"
    elif d <= 0.01:   return "FAST"
    elif d <= 0.03:   return "NORMAL"
    else:             return "SLOW"


# ──────────────────────────────────────────────────────────────────────────────
# MAZE GENERATION
# ──────────────────────────────────────────────────────────────────────────────
def generate_maze(rows, cols):
    grid = [[1] * cols for _ in range(rows)]

    def carve(r, c):
        grid[r][c] = 0
        directions = [(0, 2), (0, -2), (2, 0), (-2, 0)]
        random.shuffle(directions)
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1:
                grid[r + dr // 2][c + dc // 2] = 0
                carve(nr, nc)

    start_r = (rows // 2 // 2) * 2 + 1
    start_c = (cols // 2 // 2) * 2 + 1
    carve(start_r, start_c)
    grid[1][1] = 0
    grid[rows - 2][cols - 2] = 0
    return grid


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def get_neighbors(grid, r, c):
    neighbors = []
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and grid[nr][nc] == 0:
            neighbors.append((nr, nc))
    return neighbors


def reconstruct_path(came_from, start, goal):
    path = []
    current = goal
    while current != start:
        path.append(current)
        current = came_from[current]
    path.append(start)
    path.reverse()
    return path


# ──────────────────────────────────────────────────────────────────────────────
# DRAW FUNCTIONS
# ──────────────────────────────────────────────────────────────────────────────
def draw_grid(screen, grid, visited, path, start, goal,
              algo_name, nodes_explored, backtracks):
    screen.fill(DARK)
    path_set = set(path)

    for r in range(ROWS):
        for c in range(COLS):
            x = c * CELL_SIZE
            y = r * CELL_SIZE
            if (r, c) == start:        color = RED
            elif (r, c) == goal:       color = YELLOW
            elif (r, c) in path_set:   color = GREEN
            elif (r, c) in visited:    color = BLUE
            elif grid[r][c] == 1:      color = BLACK
            else:                      color = WHITE
            pygame.draw.rect(screen, color, (x, y, CELL_SIZE, CELL_SIZE))
            pygame.draw.rect(screen, GRAY,  (x, y, CELL_SIZE, CELL_SIZE), 1)

    bar_y = ROWS * CELL_SIZE
    pygame.draw.rect(screen, INFO_BG, (0, bar_y, WIDTH, 120))
    pygame.draw.line(screen, GRAY, (0, bar_y), (WIDTH, bar_y), 1)

    font_big  = pygame.font.SysFont("Arial", 26, bold=True)
    font_info = pygame.font.SysFont("Arial", 17)

    screen.blit(font_big.render(f"Running: {algo_name}", True, YELLOW), (10, bar_y + 8))
    screen.blit(font_info.render(f"Nodes Explored: {nodes_explored}   |   Backtracks: {backtracks}", True, TEXT_COLOR), (10, bar_y + 42))
    screen.blit(font_info.render("SPACE=Pause  UP=Slower  DOWN=Faster  |  RED=Start  YELLOW=Goal  BLUE=Explored  GREEN=Path", True, DIM_TEXT), (10, bar_y + 66))
    pygame.display.flip()


def draw_astar(screen, grid, visited, path, start, goal,
               nodes_explored, backtracks, current, g, h, f):
    screen.fill(DARK)
    path_set = set(path)

    for r in range(ROWS):
        for c in range(COLS):
            x = c * CELL_SIZE
            y = r * CELL_SIZE
            if (r, c) == start:        color = RED
            elif (r, c) == goal:       color = YELLOW
            elif (r, c) in path_set:   color = GREEN
            elif (r, c) in visited:    color = BLUE
            elif grid[r][c] == 1:      color = BLACK
            else:                      color = WHITE
            pygame.draw.rect(screen, color, (x, y, CELL_SIZE, CELL_SIZE))
            pygame.draw.rect(screen, GRAY,  (x, y, CELL_SIZE, CELL_SIZE), 1)

    bar_y = ROWS * CELL_SIZE
    pygame.draw.rect(screen, INFO_BG, (0, bar_y, WIDTH, 120))
    pygame.draw.line(screen, GRAY, (0, bar_y), (WIDTH, bar_y), 1)

    font_big   = pygame.font.SysFont("Arial", 22, bold=True)
    font_info  = pygame.font.SysFont("Arial", 16)
    font_small = pygame.font.SysFont("Arial", 15)

    screen.blit(font_big.render("Running: A*  (Priority Queue + Manhattan Heuristic)", True, YELLOW), (10, bar_y + 6))
    screen.blit(font_info.render(f"Nodes Explored: {nodes_explored}   |   Backtracks: {backtracks}", True, TEXT_COLOR), (10, bar_y + 34))

    gx = 10
    screen.blit(font_small.render(f"g(n)={g} (steps taken)   h(n)={h} (Manhattan dist)   f(n)={f} (g+h total)", True, (150, 255, 150)), (gx, bar_y + 58))
    pygame.display.flip()


def pause_screen(screen, grid, visited, path, start, goal, algo_name, result):
    path_set = set(path)
    screen.fill(DARK)

    for r in range(ROWS):
        for c in range(COLS):
            x = c * CELL_SIZE
            y = r * CELL_SIZE
            if (r, c) == start:        color = RED
            elif (r, c) == goal:       color = YELLOW
            elif (r, c) in path_set:   color = GREEN
            elif (r, c) in visited:    color = BLUE
            elif grid[r][c] == 1:      color = BLACK
            else:                      color = WHITE
            pygame.draw.rect(screen, color, (x, y, CELL_SIZE, CELL_SIZE))
            pygame.draw.rect(screen, GRAY,  (x, y, CELL_SIZE, CELL_SIZE), 1)

    bar_y = ROWS * CELL_SIZE
    pygame.draw.rect(screen, INFO_BG, (0, bar_y, WIDTH, 120))
    pygame.draw.line(screen, GRAY, (0, bar_y), (WIDTH, bar_y), 1)

    font_big  = pygame.font.SysFont("Arial", 20, bold=True)
    font_info = pygame.font.SysFont("Arial", 16)
    font_hint = pygame.font.SysFont("Arial", 15)

    screen.blit(font_big.render(f"{algo_name}  DONE", True, GREEN), (10, bar_y + 6))

    cost  = result['cost'] if result['found'] else "N/A"
    stats = (f"Nodes Explored: {result['nodes']}   |   Path Cost: {cost}   |   "
             f"Backtracks: {result['backtracks']}   |   Time: {result['time']*1000:.4f}ms   |   "
             f"Found: {'YES' if result['found'] else 'NO'}")
    screen.blit(font_info.render(stats, True, YELLOW), (10, bar_y + 38))
    screen.blit(font_hint.render("SPACE = Next Algorithm   |   R = Restart this algorithm again", True, DIM_TEXT), (10, bar_y + 66))
    pygame.display.flip()

    waiting = True
    restart = False
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    waiting = False
                if event.key == pygame.K_r:
                    restart = True
                    waiting = False
    return restart  # True = restart this algo, False = continue to next


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITHM 1: BFS
# Compute first (pure time) → then animate
# ──────────────────────────────────────────────────────────────────────────────
def bfs(screen, grid, start, goal):
    # ── STEP 1: Pure computation — no drawing, accurate time ──────────────
    queue      = deque([start])
    visited_s  = set([start])
    visited_l  = [start]          # ordered list for animation
    came_from  = {start: None}
    nodes = 0
    backtracks = 0
    bt_per_node = [0]             # backtrack count at each node step

    t0 = time.perf_counter()
    while queue:
        current = queue.popleft()
        nodes  += 1
        has_new = False
        for nb in get_neighbors(grid, current[0], current[1]):
            if nb not in visited_s:
                visited_s.add(nb)
                visited_l.append(nb)
                came_from[nb] = current
                queue.append(nb)
                has_new = True
        if not has_new:
            backtracks += 1
        bt_per_node.append(backtracks)
        if current == goal:
            break
    algo_time = time.perf_counter() - t0

    path = reconstruct_path(came_from, start, goal) if goal in came_from else []

    # ── STEP 2: Animate in correct order ──────────────────────────────────
    shown = set()
    for i, node in enumerate(visited_l):
        handle_events()
        cur_bt = bt_per_node[i] if i < len(bt_per_node) else backtracks
        wait_if_paused(screen, grid, shown, start, goal, "BFS  (Queue - FIFO)", i, cur_bt)
        shown.add(node)
        draw_grid(screen, grid, shown, [], start, goal,
                  "BFS  (Queue - FIFO)", i + 1, cur_bt)
        time.sleep(speed[0])
        if node == goal:
            break

    draw_grid(screen, grid, shown, path, start, goal,
              "BFS  (Queue - FIFO)", nodes, backtracks)

    return {"nodes": nodes, "cost": len(path) - 1 if path else 0,
            "time": algo_time, "found": bool(path),
            "path": path, "backtracks": backtracks, "visited": shown}


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITHM 2: DFS
# Compute first (pure time) → then animate
# ──────────────────────────────────────────────────────────────────────────────
def dfs(screen, grid, start, goal):
    # ── STEP 1: Pure computation ───────────────────────────────────────────
    stack     = [start]
    visited_s = set()
    visited_l = []                # ordered list for animation
    came_from = {start: None}
    nodes = 0
    backtracks = 0
    bt_per_node = []             # backtrack count at each node step

    t0 = time.perf_counter()
    while stack:
        current = stack.pop()
        if current in visited_s:
            continue
        visited_s.add(current)
        visited_l.append(current)
        nodes += 1
        unvisited = [nb for nb in get_neighbors(grid, current[0], current[1])
                     if nb not in visited_s]
        if not unvisited:
            backtracks += 1
        else:
            for nb in unvisited:
                if nb not in came_from:
                    came_from[nb] = current
                stack.append(nb)
        bt_per_node.append(backtracks)
        if current == goal:
            break
    algo_time = time.perf_counter() - t0

    path = reconstruct_path(came_from, start, goal) if goal in came_from else []

    # ── STEP 2: Animate in correct order ──────────────────────────────────
    shown = set()
    for i, node in enumerate(visited_l):
        handle_events()
        cur_bt = bt_per_node[i] if i < len(bt_per_node) else backtracks
        wait_if_paused(screen, grid, shown, start, goal, "DFS  (Stack - LIFO)", i, cur_bt)
        shown.add(node)
        draw_grid(screen, grid, shown, [], start, goal,
                  "DFS  (Stack - LIFO)", i + 1, cur_bt)
        time.sleep(speed[0])
        if node == goal:
            break

    draw_grid(screen, grid, shown, path, start, goal,
              "DFS  (Stack - LIFO)", nodes, backtracks)

    return {"nodes": nodes, "cost": len(path) - 1 if path else 0,
            "time": algo_time, "found": bool(path),
            "path": path, "backtracks": backtracks, "visited": shown}


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITHM 3: IDS
# Compute first (pure time) → then animate
# ──────────────────────────────────────────────────────────────────────────────
def ids(screen, grid, start, goal):
    # ── STEP 1: Pure computation ───────────────────────────────────────────
    total_nodes   = 0
    backtracks    = 0
    all_visited_s = set()
    all_visited_l = []            # ordered list for animation
    all_came_from = {start: None}
    found_path    = []
    found_depth   = 0

    t0 = time.perf_counter()
    for depth_limit in range(0, 300):
        stack     = [(start, 0)]
        visited   = set()
        came_from = {start: None}
        found     = False

        if depth_limit > 0:
            backtracks += 1

        while stack:
            current, depth = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            if current not in all_visited_s:
                all_visited_s.add(current)
                all_visited_l.append(current)
            all_came_from[current] = came_from.get(current)
            total_nodes += 1

            if current == goal:
                found_path  = reconstruct_path(came_from, start, goal)
                found_depth = depth_limit
                found       = True
                break

            if depth < depth_limit:
                for nb in get_neighbors(grid, current[0], current[1]):
                    if nb not in visited:
                        if nb not in came_from:
                            came_from[nb] = current
                            all_came_from[nb] = current
                        stack.append((nb, depth + 1))

        if found:
            break
    algo_time = time.perf_counter() - t0

    # ── STEP 2: Animate in correct order ──────────────────────────────────
    shown = set()
    unique_count = len(all_visited_l)
    for i, node in enumerate(all_visited_l):
        handle_events()
        # Scale both nodes and backtracks proportionally during animation
        progress     = i / max(unique_count, 1)
        approx_nodes = int(progress * total_nodes)
        approx_bt    = int(progress * backtracks)
        wait_if_paused(screen, grid, shown, start, goal, f"IDS  (depth limit = {found_depth})", approx_nodes, approx_bt)
        shown.add(node)
        if i % 5 == 0:
            draw_grid(screen, grid, shown, [], start, goal,
                      f"IDS  (depth limit = {found_depth})", approx_nodes, approx_bt)
            pygame.time.wait(100)

    draw_grid(screen, grid, shown, found_path, start, goal,
              f"IDS  (depth limit = {found_depth})", total_nodes, backtracks)

    return {"nodes": total_nodes, "cost": len(found_path) - 1 if found_path else 0,
            "time": algo_time, "found": bool(found_path),
            "path": found_path, "backtracks": backtracks, "visited": shown}


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITHM 4: A*
# Compute first (pure time) → then animate with g,h,f display
# ──────────────────────────────────────────────────────────────────────────────
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(screen, grid, start, goal):
    # ── STEP 1: Pure computation ───────────────────────────────────────────
    heap       = [(manhattan(start, goal), 0, start)]
    visited_s  = set()
    visited_l  = []               # ordered list for animation
    came_from  = {start: None}
    g_cost     = {start: 0}
    nodes = 0
    backtracks = 0
    bt_per_node = []             # backtrack count at each node step

    t0 = time.perf_counter()
    while heap:
        f, g, current = heapq.heappop(heap)
        if current in visited_s:
            continue
        visited_s.add(current)
        visited_l.append((current, g))
        nodes += 1
        added = False
        for nb in get_neighbors(grid, current[0], current[1]):
            if nb not in visited_s:
                new_g = g + 1
                if nb not in g_cost or new_g < g_cost[nb]:
                    g_cost[nb] = new_g
                    heapq.heappush(heap, (new_g + manhattan(nb, goal), new_g, nb))
                    came_from[nb] = current
                    added = True
        if not added:
            backtracks += 1
        bt_per_node.append(backtracks)
        if current == goal:
            break
    algo_time = time.perf_counter() - t0

    path = reconstruct_path(came_from, start, goal) if goal in came_from else []

    # ── STEP 2: Animate in correct order with g,h,f display ───────────────
    shown = set()
    for i, (node, g) in enumerate(visited_l):
        handle_events()
        cur_bt = bt_per_node[i] if i < len(bt_per_node) else backtracks
        wait_if_paused(screen, grid, shown, start, goal, "A*  (Priority Queue + Manhattan)", i, cur_bt)
        shown.add(node)
        h     = manhattan(node, goal)
        f_val = g + h
        draw_astar(screen, grid, shown, [], start, goal,
                   i + 1, cur_bt, node, g, h, f_val)
        time.sleep(speed[0])
        if node == goal:
            break

    draw_astar(screen, grid, shown, path, start, goal,
               nodes, backtracks, goal,
               g_cost.get(goal, 0), 0, g_cost.get(goal, 0))

    return {"nodes": nodes, "cost": len(path) - 1 if path else 0,
            "time": algo_time, "found": bool(path),
            "path": path, "backtracks": backtracks, "visited": shown}


# ──────────────────────────────────────────────────────────────────────────────
# COMPARISON TABLE — Terminal
# ──────────────────────────────────────────────────────────────────────────────
def print_comparison_table(results):
    print("\n" + "=" * 75)
    print("              ALGORITHM COMPARISON TABLE")
    print("=" * 75)
    print(f"{'Algorithm':<14} {'Nodes':>8} {'Path Cost':>10} {'Backtracks':>12} {'Time (ms)':>12}")
    print("-" * 75)
    for algo, res in results.items():
        cost = res["cost"] if res["found"] else "N/A"
        print(f"{algo:<14} {res['nodes']:>8} {str(cost):>10} "
              f"{res['backtracks']:>12} {res['time']*1000:>11.4f}ms")
    print("=" * 75)
    print("\nKey Insight:")
    print("  BFS — Level by level, least backtracks, guarantees shortest path")
    print("  DFS — Goes deep first, more backtracks, does not guarantee shortest")
    print("  IDS — Restarts every depth level, most backtracks/nodes")
    print("  A*  — Heuristic guided, very efficient, guarantees shortest path")
    print("=" * 75 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# COMPARISON TABLE — On Screen
# ──────────────────────────────────────────────────────────────────────────────
def show_table_on_screen(screen, results):
    screen.fill(DARK)

    font_title = pygame.font.SysFont("Arial", 22, bold=True)
    font_head  = pygame.font.SysFont("Arial", 16, bold=True)
    font_row   = pygame.font.SysFont("Arial", 16)
    font_small = pygame.font.SysFont("Arial", 14)

    title = font_title.render("ALGORITHM COMPARISON TABLE", True, YELLOW)
    screen.blit(title, (WIDTH // 2 - title.get_width() // 2, 20))

    col_x   = [15, 165, 290, 410, 545]
    headers = ["Algorithm", "Nodes", "Path Cost", "Backtracks", "Time (ms)"]
    y = 62

    for i, h in enumerate(headers):
        screen.blit(font_head.render(h, True, (180, 180, 255)), (col_x[i], y))

    pygame.draw.line(screen, GRAY, (10, y + 24), (WIDTH - 10, y + 24), 1)
    y += 36

    for algo, res in results.items():
        cost = str(res["cost"]) if res["found"] else "N/A"
        row  = [algo, str(res["nodes"]), cost,
                str(res["backtracks"]), f"{res['time']*1000:.4f}ms"]
        for i, val in enumerate(row):
            screen.blit(font_row.render(val, True, TEXT_COLOR), (col_x[i], y))
        y += 34

    y += 10
    pygame.draw.line(screen, GRAY, (10, y), (WIDTH - 10, y), 1)
    y += 12

    insights = [
        "BFS  — Level by level, least backtracks, guarantees shortest path",
        "DFS  — Goes deep first, more backtracks, does not guarantee shortest path",
        "IDS  — Restarts at every depth, most backtracks, complete like BFS",
        "A*   — Heuristic guided, most efficient, guarantees shortest path",
    ]
    for line in insights:
        screen.blit(font_small.render(line, True, DIM_TEXT), (15, y))
        y += 20

    footer = font_small.render("Press any key or close window to exit.", True, GRAY)
    screen.blit(footer, (WIDTH // 2 - footer.get_width() // 2, HEIGHT - 25))
    pygame.display.flip()

    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or event.type == pygame.KEYDOWN:
                waiting = False


# ──────────────────────────────────────────────────────────────────────────────
# BAR CHART
# ──────────────────────────────────────────────────────────────────────────────
def show_bar_chart(screen, results):
    import math
    screen.fill(DARK)

    font_title = pygame.font.SysFont("Arial", 20, bold=True)
    font_label = pygame.font.SysFont("Arial", 14, bold=True)
    font_small = pygame.font.SysFont("Arial", 12)
    font_val   = pygame.font.SysFont("Arial", 11)

    title = font_title.render("ALGORITHM COMPARISON — BAR CHART (Log Scale)", True, YELLOW)
    screen.blit(title, (WIDTH // 2 - title.get_width() // 2, 10))

    algos      = list(results.keys())
    bar_colors = [BLUE, GREEN, RED, YELLOW]
    metrics    = [
        ("Nodes Explored", [results[a]["nodes"]      for a in algos]),
        ("Backtracks",     [results[a]["backtracks"]  for a in algos]),
        ("Time (ms)",      [results[a]["time"] * 1000 for a in algos]),
    ]

    chart_top    = 55
    chart_bottom = HEIGHT - 110
    chart_h      = chart_bottom - chart_top
    section_w    = WIDTH // 3
    bar_w        = 34
    bar_gap      = 10

    def log_scale(val):
        return math.log10(val + 1)

    for ci, (metric_name, values) in enumerate(metrics):
        sec_x    = ci * section_w
        log_vals = [log_scale(v) for v in values]
        max_log  = max(log_vals) if max(log_vals) > 0 else 1
        total_w  = len(algos) * bar_w + (len(algos) - 1) * bar_gap
        start_x  = sec_x + (section_w - total_w) // 2

        lbl = font_label.render(metric_name, True, YELLOW)
        screen.blit(lbl, (sec_x + section_w // 2 - lbl.get_width() // 2, chart_top - 20))

        for bi, (algo, raw_val, lv, color) in enumerate(zip(algos, values, log_vals, bar_colors)):
            bar_h = int((lv / max_log) * (chart_h * 0.80))
            bar_h = max(bar_h, 6)
            bx = start_x + bi * (bar_w + bar_gap)
            by = chart_bottom - bar_h

            pygame.draw.rect(screen, color, (bx, by, bar_w, bar_h))
            pygame.draw.rect(screen, GRAY,  (bx, by, bar_w, bar_h), 1)

            val_str = f"{raw_val:.0f}ms" if metric_name == "Time (ms)" else str(int(raw_val))
            vs = font_val.render(val_str, True, TEXT_COLOR)
            screen.blit(vs, (bx + bar_w // 2 - vs.get_width() // 2, by - 14))

            ns = font_small.render(algo, True, color)
            screen.blit(ns, (bx + bar_w // 2 - ns.get_width() // 2, chart_bottom + 6))

        if ci < 2:
            pygame.draw.line(screen, (60, 60, 80),
                             (sec_x + section_w, chart_top - 20),
                             (sec_x + section_w, chart_bottom), 1)

    pygame.draw.line(screen, GRAY, (10, chart_bottom), (WIDTH - 10, chart_bottom), 2)

    note = font_small.render("* Log scale — bars show relative size, actual values shown on top", True, DIM_TEXT)
    screen.blit(note, (WIDTH // 2 - note.get_width() // 2, chart_bottom + 28))

    legend_y = HEIGHT - 30
    legend_x = WIDTH // 2 - (len(algos) * 75) // 2
    for algo, color in zip(algos, bar_colors):
        pygame.draw.rect(screen, color, (legend_x, legend_y, 12, 12))
        screen.blit(font_small.render(algo, True, TEXT_COLOR), (legend_x + 16, legend_y))
        legend_x += 75

    footer = font_small.render("Press R = New Maze & Restart  |  Any other key = Exit", True, YELLOW)
    screen.blit(footer, (WIDTH // 2 - footer.get_width() // 2, HEIGHT - 14))
    pygame.display.flip()

    waiting = True
    restart = False
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                waiting = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    restart = True
                waiting = False
    return restart


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def run_all(screen):
    random.seed(25)        # Reset seed — same maze every run
    speed[0]     = 0.03
    IDS_speed[0] = 0.001
    paused[0]    = False   # Reset pause state

    grid  = generate_maze(ROWS, COLS)
    start = (1, 1)
    goal  = (ROWS - 2, COLS - 2)
    grid[start[0]][start[1]] = 0
    grid[goal[0]][goal[1]]   = 0

    print("\n" + "=" * 60)
    print("  Visual Maze Solver - CSC-202L AI Lab")
    print("  UET Lahore | Department of Computer Science")
    print("=" * 60)
    print(f"  Grid Size     : {ROWS} x {COLS}")
    print(f"  Initial State : {start}")
    print(f"  Goal State    : {goal}")
    print("  State Space   : All open cells in the grid")
    print("=" * 60)
    print("  UP/DOWN arrows = change speed while running")
    print("  SPACE = continue after each algorithm")
    print("  R = restart with same maze at the end")
    print("=" * 60 + "\n")

    results = {}

    # ── BFS — restart loop ────────────────────────────────────────────────
    while True:
        print("Running BFS...")
        results["BFS"] = bfs(screen, grid, start, goal)
        restart = pause_screen(screen, grid, results["BFS"]["visited"],
                               results["BFS"]["path"], start, goal, "BFS", results["BFS"])
        if not restart:
            break

    # ── DFS — restart loop ────────────────────────────────────────────────
    while True:
        print("Running DFS...")
        results["DFS"] = dfs(screen, grid, start, goal)
        restart = pause_screen(screen, grid, results["DFS"]["visited"],
                               results["DFS"]["path"], start, goal, "DFS", results["DFS"])
        if not restart:
            break

    # ── IDS — restart loop ────────────────────────────────────────────────
    while True:
        print("Running IDS...")
        results["IDS"] = ids(screen, grid, start, goal)
        restart = pause_screen(screen, grid, results["IDS"]["visited"],
                               results["IDS"]["path"], start, goal, "IDS", results["IDS"])
        if not restart:
            break

    # ── A* — restart loop ─────────────────────────────────────────────────
    while True:
        print("Running A*...")
        results["A*"] = astar(screen, grid, start, goal)
        restart = pause_screen(screen, grid, results["A*"]["visited"],
                               results["A*"]["path"], start, goal, "A*", results["A*"])
        if not restart:
            break

    print_comparison_table(results)
    show_table_on_screen(screen, results)
    return show_bar_chart(screen, results)


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Visual Maze Solver - CSC-202L AI Lab | UET Lahore")

    while True:
        restart = run_all(screen)
        if not restart:
            break

    pygame.quit()
    print("Program finished. Goodbye!")


if __name__ == "__main__":
    main()