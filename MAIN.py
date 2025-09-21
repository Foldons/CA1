import numpy as np
import matplotlib
import heapq
import matplotlib.pyplot as plt
matplotlib.use("TkAgg")
from matplotlib.patches import Circle, Rectangle

#update vehicle dynamics
# drone dynamics or fixed wing
# preferabbly drones so maybe just interia and acceleration in all directions


def calc_range(pos1 , pos2):
    return np.sqrt((pos1[0]-pos2[0])**2+(pos2[1]-pos1[1])**2)





def project_goal_to_window(x, y, goal, optic_range):
    size = 2*optic_range + 1
    # window indices: i for x, j for y; center is (optic_range, optic_range)
    i_goal = optic_range + (goal[0] - x)
    j_goal = optic_range - (goal[1] - y)  # note the sign due to pos_matrix[j][i] = [x+x_delta, y - y_delta]

    # clamp to window bounds to get edge point in the right direction
    i_edge = max(0, min(size-1, i_goal))
    j_edge = max(0, min(size-1, j_goal))

    # build a small 3x3 neighborhood around the edge point (valid indices only)
    targets = []
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            jj = j_edge + dj
            ii = i_edge + di
            if 0 <= jj < size and 0 <= ii < size:
                targets.append((jj, ii))  # (row=j, col=i)
    return (int(j_goal), int(i_goal)), targets

def dijkstra_grid_avg_with_policy(A, start=(2,2), allow_diagonals=False, start_cost_is_zero=False):
    R, C = len(A), len(A[0])
    sr, sc = start
    dirs = [(1,0),(-1,0),(0,1),(0,-1)]
    if allow_diagonals:
        dirs += [(1,1),(1,-1),(-1,1),(-1,-1)]

    INF = float('inf')
    dist = [[INF]*C for _ in range(R)]
    steps = [[0]*C for _ in range(R)]
    prev = [[None]*C for _ in range(R)]

    dist[sr][sc] = 0 if start_cost_is_zero else A[sr][sc]
    steps[sr][sc] = 0

    pq = [(dist[sr][sc], 0, (sr,sc))]

    while pq:
        d, s, (r,c) = heapq.heappop(pq)
        if d != dist[r][c]:
            continue
        for dr, dc in dirs:
            nr, nc = r+dr, c+dc
            if 0 <= nr < R and 0 <= nc < C:
                nd = d + A[nr][nc]
                ns = s + 1
                if nd < dist[nr][nc]:
                    dist[nr][nc] = nd
                    steps[nr][nc] = ns
                    prev[nr][nc] = (r,c)
                    heapq.heappush(pq, (nd, ns, (nr,nc)))

    # average costs
    avg = np.full((R,C), np.nan)
    for r in range(R):
        for c in range(C):
            if dist[r][c] < INF and steps[r][c] > 0:
                avg[r,c] = dist[r][c] / (steps[r][c]+1)

    # next-step policy: for each cell, the immediate next position toward start
    next_step = np.full((R,C,2), -1, dtype=int)  # (-1,-1) means undefined
    for r in range(R):
        for c in range(C):
            if dist[r][c] < INF and (r,c) != (sr,sc):
                # walk backwards until we reach the neighbor of (r,c)
                path = []
                cur = (r,c)
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur[0]][cur[1]]
                path.reverse()
                if len(path) >= 2:
                    next_step[r,c] = path[1]  # the step right after start
    return avg, next_step
class simple_robot:
    def __init__(self, pos , goal, optic_range):
        self.x = pos[0]
        self.y = pos[1]
        self.goal = goal
        self.optic_range = optic_range
    def get_cost_function(self):
        size = 2 * self.optic_range + 1  # length of one side of the square
        cost_matrix = np.zeros((size,size))
        pos_matrix = [[None for _ in range(size)] for _ in range(size)]

        for i, x_delta in enumerate(range(-self.optic_range, self.optic_range + 1)):
            for j, y_delta in enumerate(range(-self.optic_range, self.optic_range + 1)):
                # Example: calculate cost based on distance
                cost = calc_range([self.x+x_delta, self.y -y_delta], self.goal)

                cost_matrix[j][i] = cost * 1.3
                pos_matrix[j][i] = [self.x+x_delta, self.y - y_delta]
        return cost_matrix,pos_matrix
    def update_pos(self, pos_matrix, cost_matrix):
        cost_matrix[optic_range][optic_range] = 1000
        row, col = np.unravel_index(np.argmin(cost_matrix), cost_matrix.shape)
        new_pos = pos_matrix[row][col]

        up = np.sum(cost_matrix[:optic_range, optic_range])
        down = np.sum(cost_matrix[optic_range + 1:, optic_range])
        left = np.sum(cost_matrix[optic_range, :optic_range])
        right = np.sum(cost_matrix[optic_range, optic_range + 1:])

        up_down_list = [up, down, left, right]
        dx = [0,0,-1,1]
        dy = [1,-1,0,0]
        idx = np.argmin(up_down_list)

        self.x = self.x + dx[idx]
        self.y = self.y + dy[idx]

class simple_drone:
    def __init__(self, pos , goal, optic_range,velocity, max_speed,max_accel):
        self.x = pos[0]
        self.y = pos[1]
        self.goal = goal
        self.optic_range = optic_range
        self.velocity = velocity
        self.max_speed = max_speed
        self.max_accel = max_accel
        self.speed = 0
    def get_cost_function(self):
        size = 2 * self.optic_range + 1  # length of one side of the square
        cost_matrix = np.zeros((size,size))
        pos_matrix = [[None for _ in range(size)] for _ in range(size)]

        for i, x_delta in enumerate(range(-self.optic_range, self.optic_range + 1)):
            for j, y_delta in enumerate(range(-self.optic_range, self.optic_range + 1)):
                # Example: calculate cost based on distance
                cost = calc_range([self.x+x_delta, self.y -y_delta], self.goal)

                cost_matrix[j][i] = (cost * 1.7)
                pos_matrix[j][i] = [self.x+x_delta, self.y - y_delta]
        return cost_matrix,pos_matrix

    def update_pos(self, cost_matrix, optic_range, target=None):
        cost_matrix[optic_range][optic_range] = 1000
        grad_y, grad_x = np.gradient(cost_matrix)  # dCost/dy, dCost/dx

        row, col = np.unravel_index(np.argmin(cost_matrix), cost_matrix.shape)

        # Compute acceleration (go to lower cost)
        ax = -grad_x[row, col]
        ay = -grad_y[row, col]

        # Normalize accelertaion within bounds
        acc = np.array([ax, ay])
        acc = np.clip(acc, -self.max_accel, self.max_accel)

        self.velocity += acc * 1

        speed = np.sqrt(np.square(self.velocity[0]) + np.square(self.velocity[1]))
        if speed > self.max_speed:
            self.velocity = (self.velocity / speed) * self.max_speed
        self.speed = np.sqrt(np.square(self.velocity[0]) + np.square(self.velocity[1]))


        self.x += self.velocity[0] *1
        self.y -= self.velocity[1] *1







class simple_round_obstacle:
    def __init__(self, pos ,min_range,max_range, min_cost,max_cost):
        self.pos = pos
        self.min_range = min_range
        self.max_range = max_range
        self.min_cost = min_cost
        self.max_cost = max_cost

    def additive_cost(self, pos_matrix,cost_matrix):
        added_value = np.zeros(np.shape(cost_matrix))
        for i in range(len(pos_matrix)):
            for j in range(len(pos_matrix)):
                distance = calc_range(self.pos, pos_matrix[i][j])
                add_cost = 0
                if distance < self.max_range:
                    add_cost = self.min_cost + (self.max_cost-self.min_cost) * (self.max_range-distance)/(self.max_range-self.min_range)
                    #add_cost = self.min_cost + self.max_cost * (self.max_range - distance)/(1) ** 2
                    #add_cost = self.min_cost + self.max_cost / (distance + 1e-6)
                    #add_cost = self.min_cost + self.max_cost * np.exp(-(distance / self.max_range))


                cost_matrix[i][j] += add_cost
                added_value[i][j]= add_cost
        return cost_matrix, added_value




if __name__ == "__main__":
    optic_range = 10
    pos_obst1 = [15,65]
    pos_obst2 = [85,35]
    pos_obst3 = [25,30]
    radius1 = 40
    radius2 = 40
    radius3 = 25


    radius1 = 30
    radius2 = 30
    radius3 = 15


    min_radius1 = 20
    min_radius2 =20
    min_radius3 = 15

    min_radius1 = 0
    min_radius2 =0
    min_radius3 = 0

    #opt1 = simple_robot([0,0],[100,100],optic_range)
    opt1 = simple_drone([0,0],[100,100],optic_range,[0,0],6,6)
    obst1 = simple_round_obstacle(pos_obst1,min_radius1,radius1,10,10)#0.97)
    obst2 = simple_round_obstacle(pos_obst2,min_radius2,radius2,10,10)
    obst3 = simple_round_obstacle(pos_obst3,min_radius3,radius3,10,10)

    obst_list = [obst1,obst2,obst3]

    x_list = []
    y_list = []
    speed_list = []

    while abs(calc_range([opt1.x,opt1.y],[100,100]))>10:
        print("new position.... :"+str([opt1.x,opt1.y]))
        x_list.append(opt1.x)
        y_list.append(opt1.y)
        speed_list.append(opt1.speed)



        cost_matrix, pos_matrix = opt1.get_cost_function()

        # this is a horribly complicated and shitty way of dividing the total added cost by the amount of active constraints
        cost_matrix, added_value1 = obst1.additive_cost(pos_matrix,cost_matrix)
        cost_matrix, added_value2 = obst2.additive_cost(pos_matrix,cost_matrix)
        cost_matrix, added_value3 = obst3.additive_cost(pos_matrix,cost_matrix)
        counter = 0
        for matrix in [added_value3,added_value2,added_value1]:
            if np.max(matrix)>0:
                counter +=1
        print(counter)
        cost_matrix = cost_matrix - added_value1 - added_value3 - added_value2 + (added_value3+added_value2 + added_value1)/np.max([counter,1])


        #opt1.update_pos(pos_matrix, cost_matrix)
        opt1.update_pos(cost_matrix, optic_range)

    plt.plot(x_list, y_list,color='k')
    plt.scatter(100, 100)
    plt.scatter(pos_obst1[0], pos_obst1[1])
    plt.scatter(pos_obst2[0], pos_obst2[1])
    plt.scatter(pos_obst3[0],pos_obst3[1])

    # Add circles with radius 20 around each obstacle
    circle1 = Circle((pos_obst1[0], pos_obst1[1]), radius1, color='b', fill=False, linewidth=1)
    circle2 = Circle((pos_obst2[0], pos_obst2[1]), radius2, color='b', fill=False, linewidth=1)
    circle3 = Circle((pos_obst3[0], pos_obst3[1]), radius3, color='b', fill=False, linewidth=1)

    circle12 = Circle((pos_obst1[0], pos_obst1[1]), min_radius1, color='r', fill=False, linewidth=1)
    circle22 = Circle((pos_obst2[0], pos_obst2[1]), min_radius2, color='r', fill=False, linewidth=1)
    circle32 = Circle((pos_obst3[0], pos_obst3[1]), min_radius3, color='r', fill=False, linewidth=1)


    ax = plt.gca()
    ax.add_patch(circle1)
    ax.add_patch(circle2)
    ax.add_patch(circle3)

    ax.add_patch(circle12)
    ax.add_patch(circle22)
    ax.add_patch(circle32)
    plt.axis('equal')  # keep circle shape
    plt.grid()
    plt.show()

    plt.plot(speed_list)
    plt.show()
