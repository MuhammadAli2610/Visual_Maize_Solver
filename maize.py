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
IDS_DELAY   = 0.0001  # Very fast for IDS
ASTAR_DELAY = 0.03

# ─── PAUSE STATE — shared across all algorithms ───────────────────────────────
paused = [False]   # list so it's mutable inside functions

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
PAUSE_CLR  = (255, 100, 100)   # Red color for PAUSED text


# ──────────────────────────────────────────────────────────────────────────────
# EVENT HANDLER — handles quit and SPACE pause/resume
# ──────────────────────────────────────────────────────────────────────────────
def handle_events():
    """Handle quit and SPACE key for pause/resume."""
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit(); exit()
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                paused[0] = not paused[0]   # Toggle pause


def wait_if_paused(screen, grid, visited, path, start, goal, algo_name, nodes, backtracks):
    """If paused, keep showing current state until SPACE is pressed again."""
    while paused[0]:
        # Redraw with PAUSED label
        draw_grid(screen, grid, visited, path, start, goal,
                  algo_name, nodes, backtracks, is_paused=True)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused[0] = False   # Resume
        pygame.time.wait(50)   # Small wait to avoid CPU overuse while paused


# ──────────────────────────────────────────────────────────────────────────────
# MAZE GENERATION using Recursive Backtracking
# ──────────────────────────────────────────────────────────────────────────────
def generate_maze(rows, cols):
    """
    Generate maze using recursive backtracking.
    Returns 2D grid: 1 = wall, 0 = open path.
    Carves from center so paths spread in all directions (no easy shortcuts).
    """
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
# DRAW FUNCTION
# ──────────────────────────────────────────────────────────────────────────────
def draw_grid(screen, grid, visited, path, start, goal,
              algo_name, nodes_explored, backtracks, is_paused=False):
    screen.fill(DARK)

    path_set = set(path)

    for r in range(ROWS):
        for c in range(COLS):
            x = c * CELL_SIZE
            y = r * CELL_SIZE
            if (r, c) == start:
                color = RED
            elif (r, c) == goal:
                color = YELLOW
            elif (r, c) in path_set:
                color = GREEN
            elif (r, c) in visited:
                color = BLUE
            elif grid[r][c] == 1:
                color = BLACK
            else:
                color = WHITE
            pygame.draw.rect(screen, color, (x, y, CELL_SIZE, CELL_SIZE))
            pygame.draw.rect(screen, GRAY,  (x, y, CELL_SIZE, CELL_SIZE), 1)

    bar_y = ROWS * CELL_SIZE
    pygame.draw.rect(screen, INFO_BG, (0, bar_y, WIDTH, 120))
    pygame.draw.line(screen, GRAY, (0, bar_y), (WIDTH, bar_y), 1)

    font_big  = pygame.font.SysFont("Arial", 26, bold=True)
    font_info = pygame.font.SysFont("Arial", 17)

    # Show PAUSED or Running in algo name line
    if is_paused:
        screen.blit(font_big.render(f"⏸ PAUSED: {algo_name}  — Press SPACE to Resume", True, PAUSE_CLR),
                    (10, bar_y + 8))
    else:
        screen.blit(font_big.render(f"Running: {algo_name}", True, YELLOW),
                    (10, bar_y + 8))

    line1 = f"Nodes Explored: {nodes_explored}   |   Backtracks: {backtracks}"
    screen.blit(font_info.render(line1, True, TEXT_COLOR), (10, bar_y + 42))

    line2 = "SPACE = Pause / Resume   |   RED=Start  YELLOW=Goal  BLUE=Explored  GREEN=Path  BLACK=Wall"
    screen.blit(font_info.render(line2, True, DIM_TEXT), (10, bar_y + 66))

    pygame.display.flip()


# ──────────────────────────────────────────────────────────────────────────────
# PAUSE SCREEN — waits for SPACE key after each algorithm finishes
# ──────────────────────────────────────────────────────────────────────────────
def pause_screen(screen, grid, visited, path, start, goal, algo_name, result):
    """Show final state + stats. Wait for SPACE to continue."""
    path_set = set(path)
    screen.fill(DARK)

    for r in range(ROWS):
        for c in range(COLS):
            x = c * CELL_SIZE
            y = r * CELL_SIZE
            if (r, c) == start:
                color = RED
            elif (r, c) == goal:
                color = YELLOW
            elif (r, c) in path_set:
                color = GREEN
            elif (r, c) in visited:
                color = BLUE
            elif grid[r][c] == 1:
                color = BLACK
            else:
                color = WHITE
            pygame.draw.rect(screen, color, (x, y, CELL_SIZE, CELL_SIZE))
            pygame.draw.rect(screen, GRAY,  (x, y, CELL_SIZE, CELL_SIZE), 1)

    bar_y = ROWS * CELL_SIZE
    pygame.draw.rect(screen, INFO_BG, (0, bar_y, WIDTH, 120))
    pygame.draw.line(screen, GRAY, (0, bar_y), (WIDTH, bar_y), 1)

    font_big  = pygame.font.SysFont("Arial", 20, bold=True)
    font_info = pygame.font.SysFont("Arial", 16)
    font_hint = pygame.font.SysFont("Arial", 15)

    screen.blit(font_big.render(f"{algo_name}  DONE  —  Press SPACE for next algorithm", True, GREEN),
                (10, bar_y + 6))

    cost = result['cost'] if result['found'] else "N/A"
    stats = (f"Nodes Explored: {result['nodes']}   |   "
             f"Path Cost: {cost}   |   "
             f"Backtracks: {result['backtracks']}   |   "
             f"Time: {result['time']*1000:.4f}ms   |   "
             f"Found: {'YES' if result['found'] else 'NO'}")
    screen.blit(font_info.render(stats, True, YELLOW), (10, bar_y + 38))
    screen.blit(font_hint.render("Take screenshot now, then press SPACE to continue.", True, DIM_TEXT),
                (10, bar_y + 66))

    pygame.display.flip()

    # Reset pause state and wait for SPACE
    paused[0] = False
    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                waiting = False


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
# PURE ALGORITHM RUNNERS — no pygame, just computation
# These give accurate timing
# ──────────────────────────────────────────────────────────────────────────────
def pure_bfs(grid, start, goal):
    """Run BFS without any drawing — pure computation for accurate timing."""
    queue        = deque([start])
    visited_set  = set([start])
    visited_list = [start]        # Ordered list for correct animation
    came_from    = {start: None}
    nodes = 0
    backtracks = 0
    t0 = time.perf_counter()
    while queue:
        current = queue.popleft()
        nodes += 1
        has_new = False
        for nb in get_neighbors(grid, current[0], current[1]):
            if nb not in visited_set:
                visited_set.add(nb)
                visited_list.append(nb)
                came_from[nb] = current
                queue.append(nb)
                has_new = True
        if not has_new:
            backtracks += 1
        if current == goal:
            path = reconstruct_path(came_from, start, goal)
            return path, nodes, backtracks, time.perf_counter() - t0, visited_list
    return None, nodes, backtracks, time.perf_counter() - t0, visited_list


def pure_dfs(grid, start, goal, max_depth=500):
    """Run DFS without any drawing — pure computation for accurate timing."""
    stack        = [start]
    visited_set  = set()
    visited_list = []             # Ordered list for correct animation
    came_from    = {start: None}
    nodes = 0
    backtracks = 0
    t0 = time.perf_counter()
    while stack:
        current = stack.pop()
        if current in visited_set:
            continue
        visited_set.add(current)
        visited_list.append(current)
        nodes += 1
        unvisited = [nb for nb in get_neighbors(grid, current[0], current[1])
                     if nb not in visited_set]
        if not unvisited:
            backtracks += 1
        else:
            for nb in unvisited:
                if nb not in came_from:
                    came_from[nb] = current
                stack.append(nb)
        if current == goal:
            path = reconstruct_path(came_from, start, goal)
            return path, nodes, backtracks, time.perf_counter() - t0, visited_list
    return None, nodes, backtracks, time.perf_counter() - t0, visited_list


def pure_ids(grid, start, goal):
    """Run IDS without any drawing — pure computation for accurate timing."""
    total_nodes  = 0
    backtracks   = 0
    t0           = time.perf_counter()
    all_visited_set  = set()
    all_visited_list = []         # Ordered list for correct animation
    all_came_from    = {start: None}
    for depth_limit in range(0, 300):
        stack     = [(start, 0)]
        visited   = set()
        came_from = {start: None}
        if depth_limit > 0:
            backtracks += 1
        while stack:
            current, depth = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            if current not in all_visited_set:
                all_visited_set.add(current)
                all_visited_list.append(current)
            all_came_from[current] = came_from.get(current)
            total_nodes += 1
            if current == goal:
                path = reconstruct_path(came_from, start, goal)
                return path, total_nodes, backtracks, time.perf_counter() - t0, all_visited_list
            if depth < depth_limit:
                for nb in get_neighbors(grid, current[0], current[1]):
                    if nb not in visited:
                        if nb not in came_from:
                            came_from[nb] = current
                            all_came_from[nb] = current
                        stack.append((nb, depth + 1))
    return None, total_nodes, backtracks, time.perf_counter() - t0, all_visited_list


def pure_astar(grid, start, goal):
    """Run A* without any drawing — pure computation for accurate timing."""
    heap         = [(manhattan(start, goal), 0, start)]
    visited_set  = set()
    visited_list = []             # Ordered list for correct animation
    came_from    = {start: None}
    g_cost       = {start: 0}
    nodes = 0
    backtracks = 0
    t0 = time.perf_counter()
    while heap:
        f, g, current = heapq.heappop(heap)
        if current in visited_set:
            continue
        visited_set.add(current)
        visited_list.append(current)
        nodes += 1
        added = False
        for nb in get_neighbors(grid, current[0], current[1]):
            if nb not in visited_set:
                new_g = g + 1
                if nb not in g_cost or new_g < g_cost[nb]:
                    g_cost[nb] = new_g
                    heapq.heappush(heap, (new_g + manhattan(nb, goal), new_g, nb))
                    came_from[nb] = current
                    added = True
        if not added:
            backtracks += 1
        if current == goal:
            path = reconstruct_path(came_from, start, goal)
            return path, nodes, backtracks, time.perf_counter() - t0, visited_list
    return None, nodes, backtracks, time.perf_counter() - t0, visited_list


# ──────────────────────────────────────────────────────────────────────────────
# ANIMATE — replays the solution path visually after algorithm finishes
# ──────────────────────────────────────────────────────────────────────────────
def animate(screen, grid, visited_list, path, start, goal, algo_name, nodes, backtracks, delay):
    """Animate the exploration by replaying visited nodes in correct order."""
    shown     = set()
    total     = len(visited_list)
    path_set  = set(path) if path else set()

    for i, node in enumerate(visited_list):
        handle_events()
        wait_if_paused(screen, grid, shown, [], start, goal,
                       algo_name, i + 1, backtracks)
        shown.add(node)

        if "IDS" in algo_name:
            # IDS: draw every 50 nodes, no sleep
            if i % 50 == 0:
                draw_grid(screen, grid, shown, [], start, goal,
                          algo_name, i + 1, backtracks)
                pygame.event.pump()
        else:
            draw_grid(screen, grid, shown, [], start, goal,
                      algo_name, i + 1, backtracks)
            time.sleep(delay)

    # Show final path
    draw_grid(screen, grid, shown, path if path else [],
              start, goal, algo_name, nodes, backtracks)


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITHM 1: BFS
# ──────────────────────────────────────────────────────────────────────────────
def bfs(screen, grid, start, goal):
    """BFS: compute first (accurate time), then animate."""
    path, nodes, backtracks, elapsed, visited = pure_bfs(grid, start, goal)
    animate(screen, grid, visited, path, start, goal,
            "BFS  (Queue - FIFO)", nodes, backtracks, BFS_DELAY)
    return {"nodes": nodes, "cost": len(path)-1 if path else 0,
            "time": elapsed, "found": path is not None,
            "path": path or [], "backtracks": backtracks, "visited": visited}


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITHM 2: DFS
# ──────────────────────────────────────────────────────────────────────────────
def dfs(screen, grid, start, goal):
    """DFS: compute first (accurate time), then animate."""
    path, nodes, backtracks, elapsed, visited = pure_dfs(grid, start, goal)
    animate(screen, grid, visited, path, start, goal,
            "DFS  (Stack - LIFO)", nodes, backtracks, DFS_DELAY)
    return {"nodes": nodes, "cost": len(path)-1 if path else 0,
            "time": elapsed, "found": path is not None,
            "path": path or [], "backtracks": backtracks, "visited": visited}


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITHM 3: IDS
# ──────────────────────────────────────────────────────────────────────────────
def ids(screen, grid, start, goal):
    """IDS: compute first (accurate time), then animate."""
    path, nodes, backtracks, elapsed, visited = pure_ids(grid, start, goal)
    animate(screen, grid, visited, path, start, goal,
            "IDS  (Iterative Deepening)", nodes, backtracks, IDS_DELAY)
    return {"nodes": nodes, "cost": len(path)-1 if path else 0,
            "time": elapsed, "found": path is not None,
            "path": path or [], "backtracks": backtracks, "visited": visited}


# ──────────────────────────────────────────────────────────────────────────────
# ALGORITHM 4: A*
# ──────────────────────────────────────────────────────────────────────────────
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(screen, grid, start, goal):
    """A*: compute first (accurate time), then animate."""
    path, nodes, backtracks, elapsed, visited = pure_astar(grid, start, goal)
    animate(screen, grid, visited, path, start, goal,
            "A*  (Priority Queue + Manhattan)", nodes, backtracks, ASTAR_DELAY)
    return {"nodes": nodes, "cost": len(path)-1 if path else 0,
            "time": elapsed, "found": path is not None,
            "path": path or [], "backtracks": backtracks, "visited": visited}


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

    metrics = [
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

        for bi, (algo, raw_val, lv, color) in enumerate(
                zip(algos, values, log_vals, bar_colors)):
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
    """Generate maze and run all 4 algorithms."""
    paused[0] = False   # Reset pause on each run
    random.seed(25)     # Reset seed so maze is always the same every run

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
    print("  SPACE = Pause / Resume while algorithm is running")
    print("  SPACE = Continue to next algorithm after it finishes")
    print("  R     = Restart with new maze at the end")
    print("=" * 60 + "\n")

    results = {}

    print("Running BFS...")
    results["BFS"] = bfs(screen, grid, start, goal)
    pause_screen(screen, grid, results["BFS"]["visited"],
                 results["BFS"]["path"], start, goal, "BFS", results["BFS"])

    print("Running DFS...")
    results["DFS"] = dfs(screen, grid, start, goal)
    pause_screen(screen, grid, results["DFS"]["visited"],
                 results["DFS"]["path"], start, goal, "DFS", results["DFS"])

    print("Running IDS...")
    results["IDS"] = ids(screen, grid, start, goal)
    pause_screen(screen, grid, results["IDS"]["visited"],
                 results["IDS"]["path"], start, goal, "IDS", results["IDS"])

    print("Running A*...")
    results["A*"] = astar(screen, grid, start, goal)
    pause_screen(screen, grid, results["A*"]["visited"],
                 results["A*"]["path"], start, goal, "A*", results["A*"])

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