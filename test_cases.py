from MAIN import *


def testcase1():
    optic_range = 20
    pos_obst1 = [50,50]

    radius1 = 40
    min_radius1 = 30


    #opt1 = simple_robot([0,0],[100,100],optic_range)
    opt1 = simple_drone([0,0],[100,100],optic_range,[0,0],5,2)
    obst1 = simple_round_obstacle(pos_obst1,min_radius1,radius1,0.2,0.8)#0.97)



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

        counter = 0
        for matrix in [added_value1]:
            if np.max(matrix)>0:
                counter +=1
        print(counter)
        cost_matrix = cost_matrix - added_value1 + (added_value1)/np.max([counter,1])


        #opt1.update_pos(pos_matrix, cost_matrix)
        opt1.update_pos(cost_matrix, optic_range)

    fig, ax = plt.subplots(figsize=(6, 6))

    # Drone path
    ax.plot(x_list, y_list, color='k', label="Drone path")

    # Target and obstacle
    ax.scatter(100,100, color='g', s=80, label="Target")
    ax.scatter(*pos_obst1, color='k', marker="x", s=80, label="Obstacle center")

    # Add circles for geofences
    circle_soft = Circle(pos_obst1, radius1, color='b', fill=False, linewidth=1.5, label="Soft geofence")
    circle_hard = Circle(pos_obst1, min_radius1, color='r', fill=False, linewidth=1.5, label="Hard geofence")

    ax.add_patch(circle_soft)
    ax.add_patch(circle_hard)

    # Formatting
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.legend()
    ax.set_title("Drone navigation with hard vs. soft geofence")

    plt.show()


def testcase2():
    optic_range = 10
    pos_obst1 = [55, 75]
    pos_obst2 = [35, 95]
    pos_obst3 = [35, 30]
    radius1 = 30
    radius2 = 30
    radius3 = 30

    #radius1 = 20
    #radius2 = 30
    #radius3 = 15

    min_radius1 = 20
    min_radius2 = 20
    min_radius3 = 20

    #min_radius1 = 0
    #min_radius2 = 0
    #min_radius3 = 0

    # opt1 = simple_robot([0,0],[100,100],optic_range)
    opt1 = simple_drone([0, 0], [100, 100], optic_range, [0, 0], 6, 1)
    obst1 = simple_round_obstacle(pos_obst1, min_radius1, radius1, 0, 2)  # 0.97)
    obst2 = simple_round_obstacle(pos_obst2, min_radius2, radius2, 0, 1)
    obst3 = simple_round_obstacle(pos_obst3, min_radius3, radius3, 0.5, 1)

    obst_list = [obst1, obst2, obst3]

    x_list = []
    y_list = []
    speed_list = []

    while abs(calc_range([opt1.x, opt1.y], [100, 100])) > 10:
        print("new position.... :" + str([opt1.x, opt1.y]))
        x_list.append(opt1.x)
        y_list.append(opt1.y)
        speed_list.append(opt1.speed)

        cost_matrix, pos_matrix = opt1.get_cost_function()

        # this is a horribly complicated and shitty way of dividing the total added cost by the amount of active constraints
        cost_matrix, added_value1 = obst1.additive_cost(pos_matrix, cost_matrix)
        cost_matrix, added_value2 = obst2.additive_cost(pos_matrix, cost_matrix)
        cost_matrix, added_value3 = obst3.additive_cost(pos_matrix, cost_matrix)
        counter = 0
        for matrix in [added_value3, added_value2, added_value1]:
            if np.max(matrix) > 0:
                counter += 1
        print(counter)
        cost_matrix = cost_matrix - added_value1 - added_value3 - added_value2 + (
                    added_value3 + added_value2 + added_value1) / np.max([counter, 1])

        # opt1.update_pos(pos_matrix, cost_matrix)
        opt1.update_pos(cost_matrix, optic_range)

    fig, ax = plt.subplots(figsize=(6, 6))

    # Drone path
    ax.plot(x_list, y_list, color='k', label="Drone path")

    # Target and obstacle
    ax.scatter(100,100, color='g', s=80, label="Target")
    ax.scatter(*pos_obst1, color='k', marker="x", s=80, label="Obstacle center")
    ax.scatter(*pos_obst2, color='k', marker="x", s=80)

    ax.scatter(*pos_obst3, color='k', marker="x", s=80)


    # Add circles for geofences
    circle_soft = Circle(pos_obst1, radius1, color='b', fill=False, linewidth=1.5, label="Soft geofence")
    circle_hard = Circle(pos_obst1, min_radius1, color='r', fill=False, linewidth=1.5, label="Hard geofence")

    circle_soft2 = Circle(pos_obst2, radius2, color='b', fill=False, linewidth=1.5)
    circle_hard2 = Circle(pos_obst2, min_radius2, color='r', fill=False, linewidth=1.5)

    circle_soft3 = Circle(pos_obst3, radius3, color='b', fill=False, linewidth=1.5)
    circle_hard3 = Circle(pos_obst3, min_radius3, color='r', fill=False, linewidth=1.5)

    ax.add_patch(circle_soft)
    ax.add_patch(circle_hard)

    ax.add_patch(circle_soft2)
    ax.add_patch(circle_hard2)

    ax.add_patch(circle_soft3)
    ax.add_patch(circle_hard3)

    # Formatting
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.legend()
    ax.set_title("Drone navigation with hard vs. soft geofence")

    plt.show()


testcase2()