# baseline_team.py
# check
# ---------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


# baseline_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

import random
import util

from capture_agents import CaptureAgent
from game import Directions
from util import nearest_point
from collections import deque


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='OffensiveReflexAgent', second='DefensiveReflexAgent', num_training=0):
    """
    This function should return a list of two agents that will form the
    team, initialized using firstIndex and secondIndex as their agent
    index numbers.  isRed is True if the red team is being created, and
    will be False if the blue team is being created.

    As a potentially helpful development aid, this function can take
    additional string-valued keyword arguments ("first" and "second" are
    such arguments in the case of this function), which will come from
    the --redOpts and --blueOpts command-line arguments to capture.py.
    For the nightly contest, however, your team will be created without
    any extra arguments, so you should make sure that the default
    behavior is what you want for the nightly contest.
    """
    return [eval(first)(first_index), eval(second)(second_index)]


##########
# Agents #
##########

class ReflexCaptureAgent(CaptureAgent):
    """
    A base class for reflex agents that choose score-maximizing actions
    """

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None

    def register_initial_state(self, game_state):
        self.start = game_state.get_agent_position(self.index)
        CaptureAgent.register_initial_state(self, game_state)
        self.walls = game_state.get_walls()
        my_x = self.walls.width // 2 - 1 if self.red else self.walls.width // 2
        self.home_border = [(my_x, y) for y in range(self.walls.height) if not self.walls[my_x][y]]
        #entries of the enemy border that we can step into
        enemy_x = my_x + 1 if self.red else my_x - 1
        self.entries = [(enemy_x, y) for y in range(self.walls.height) if not self.walls[enemy_x][y] and not self.walls[my_x][y]]
        
        mid = self.walls.width // 2
        xs = range(0, mid) if self.red else range(mid, self.walls.width)
        self.home_cells = set((x, y) for x in xs for y in range(self.walls.height) if not self.walls[x][y])
        self.home_dist = {c: self.bfs_home(c) for c in self.home_cells}

    def bfs_home(self, start):
        """Distances from start to every home cell, moving only through home cells"""
        dist = {start: 0}
        queue = deque([start])
        while queue:
            x, y = queue.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nxt = (x + dx, y + dy)
                if nxt in self.home_cells and nxt not in dist:
                    dist[nxt] = dist[(x, y)] + 1
                    queue.append(nxt)
        return dist

    def home_distance(self, a, b):
        """Maze distance without trespasing the border"""
        if a in self.home_dist and b in self.home_dist[a]: # Basically if we can reach b from a without surpassing te border
            return self.home_dist[a][b]
        if a not in self.home_cells: # edge case in which a is in enemy side
            return 999
        return self.get_maze_distance(a, b)

    #Our own helpers
    def get_enemies(self, state):
        return [state.get_agent_state(i) for i in self.get_opponents(state)]
    
    def active_ghosts(self, state):
        """Positions of the ghosts that we can see that they are not scared"""
        enemies = self.get_enemies(state)
        return [e.get_position() for e in enemies if not e.is_pacman and e.get_position() is not None and e.scared_timer == 0]

    def invaders(self, state):
        """Positions of the rival pacmans that are in our side"""
        enemies = self.get_enemies(state)
        return [e.get_position() for e in enemies if e.is_pacman and e.get_position() is not None] 
    
    def invaders_somewhere(self, state):
        """Boolean to know when some rival is in our side"""
        enemies = self.get_enemies(state)
        return any(e.is_pacman for e in enemies)

    def dist_to_home(self, pos):
        """Distance to the nearest home_border position"""
        return min(self.get_maze_distance(pos, b) for b in self.home_border)

    def was_eaten(self, i, before, after):
        """Boolean to know when an agent was eaten"""
        start_i = before.get_initial_agent_position(i)
        pos_before = before.get_agent_state(i).get_position()
        pos_after = after.get_agent_state(i).get_position()
        return pos_before is not None and pos_before != start_i and pos_after == start_i

    def choose_action(self, game_state):
        """
        Picks among the actions with the highest Q(s,a).
        """
        actions = game_state.get_legal_actions(self.index)

        # You can profile your evaluation time by uncommenting these lines
        # start = time.time()
        values = [self.evaluate(game_state, a) for a in actions]
        # print 'eval time for agent %d: %.4f' % (self.index, time.time() - start)

        max_value = max(values)
        best_actions = [a for a, v in zip(actions, values) if v == max_value]

        food_left = len(self.get_food(game_state).as_list())

        if food_left <= 2:
            best_dist = 9999
            best_action = None
            for action in actions:
                successor = self.get_successor(game_state, action)
                pos2 = successor.get_agent_position(self.index)
                dist = self.get_maze_distance(self.start, pos2)
                if dist < best_dist:
                    best_action = action
                    best_dist = dist
            return best_action

        return random.choice(best_actions)

    def get_successor(self, game_state, action):
        """
        Finds the next successor which is a grid position (location tuple).
        """
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != nearest_point(pos):
            # Only half a grid position was covered
            return successor.generate_successor(self.index, action)
        else:
            return successor

    def evaluate(self, game_state, action):
        """
        Computes a linear combination of features and feature weights
        """
        features = self.get_features(game_state, action)
        weights = self.get_weights(game_state, action)
        return features * weights

    def get_features(self, game_state, action):
        """
        Returns a counter of features for the state
        """
        features = util.Counter()
        successor = self.get_successor(game_state, action)
        features['successor_score'] = self.get_score(successor)
        return features

    def get_weights(self, game_state, action):
        """
        Normally, weights do not depend on the game state.  They can be either
        a counter or a dictionary.
        """
        return {'successor_score': 1.0}


class OffensiveReflexAgent(ReflexCaptureAgent):
    """
    A reflex agent that seeks food. This is an agent
    we give you to get an idea of what an offensive agent might look like,
    but it is by no means the best or only way to build an offensive agent.
    """
    MAX_TRAPPED_TURNS = 10
    DEFEND_TURNS_LEFT = 50
    GHOST_DANGER_RADIUS = 5
    BLOCK_PATIENCE = 3
    ENTRY_COMMIT = 15

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.trapped = False
        self.trapped_turns = 0
        self.target_capsule = None
        self.blocked_turns = 0
        self.entry = None
        self.entry_turns = 0
        self.helping = False

    def choose_action(self, game_state):
        self.trapped = self.is_trapped(game_state)
        self.update_capsule_target(game_state)
        self.update_entry(game_state)
        self.helping = self.should_help(game_state)
        return super().choose_action(game_state)

    def should_help(self, game_state):
        """Help the defender when both enemies are invading and I'm a healthy ghost at home"""
        me = game_state.get_agent_state(self.index)
        n_pacmen = sum(e.is_pacman for e in self.get_enemies(game_state))
        return n_pacmen == 2 and not me.is_pacman and me.scared_timer == 0


    def update_entry(self, game_state):
        """When an enemy block us all the time, we pick the entry where we get first"""
        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        ghosts = self.active_ghosts(game_state)

        if my_state.is_pacman or not ghosts:
            self.blocked_turns = 0
            self.entry = None
            self.entry_turns = 0
            return

        def margin(e): 
            """Compute the number of turns of advantage that our agent has for reaching the entry"""
            return min(self.get_maze_distance(g, e) for g in ghosts) - self.get_maze_distance(my_pos, e)
        
        near_border = self.dist_to_home(my_pos) <= 2 #Am I near to the border?
        ghost_close = any(self.get_maze_distance(my_pos, g) <= self.GHOST_DANGER_RADIUS for g in ghosts)
        if near_border and ghost_close: #I'm blocked
            self.blocked_turns += 1
        else:
            self.blocked_turns = 0

        if self.entry:
            self.entry_turns += 1
            if self.entry_turns > self.ENTRY_COMMIT or margin(self.entry) <= 0:
                self.entry = None
            else:
                return
        if self.blocked_turns >= self.BLOCK_PATIENCE:
            best = max(self.entries, key=margin)
            if margin(best) > 0:
                self.entry = best
                self.entry_turns = 0

    def is_trapped(self, game_state):
        """This function is a boolean to know if we're trapped using the macro MAX_TRAPPED_TURNS and DEFEND_TURNS_LEFT"""
        my_state = game_state.get_agent_state(self.index)
        if not my_state.is_pacman:
            self.trapped_turns = 0
            return False

        ghosts = [nearest_point(g) for g in self.active_ghosts(game_state)] # nearest_point because we'll use the position for walls and we need int
        if not ghosts:
            self.trapped_turns = 0
            return False

        dangerous = set()
        for gx, gy in ghosts:
            dangerous.add((gx, gy))
            for near_x, near_y in ((gx + 1, gy), (gx - 1, gy), (gx, gy + 1), (gx, gy - 1)):
                if not self.walls[near_x][near_y]:
                    dangerous.add((near_x, near_y))

        home_positions = set(self.home_border) #frontier with enemy
        capsules = set(self.get_capsules(game_state)) 
        food = set(self.get_food(game_state).as_list())

        #BFS to find if there is an exit
        start = nearest_point(my_state.get_position())
        queue = [start]
        visited = {start}
        reachable_food = 0

        while queue:
            cell = queue.pop(0)
            if cell in home_positions or cell in capsules:
                self.trapped_turns = 0
                return False
            if cell in food:
                reachable_food += 1
            
            x, y = cell
            for near_cell in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if near_cell not in visited and not self.walls[near_cell[0]][near_cell[1]] and near_cell not in dangerous:
                    visited.add(near_cell)
                    queue.append(near_cell)

        self.trapped_turns += 1

        if reachable_food == 0:
            return True
        turns_left = game_state.data.timeleft // 4
        if self.get_score(game_state) > 0 and turns_left < self.DEFEND_TURNS_LEFT: #If we're winning go defend
            return True

        if self.trapped_turns > self.MAX_TRAPPED_TURNS:
            return True
        return False

    def update_capsule_target(self, game_state):
        """Function to decide if we should run to a capsule and to which one """
        self.target_capsule = None
        my_pos = game_state.get_agent_state(self.index).get_position()
        active_ghosts = self.active_ghosts(game_state)
        capsules = self.get_capsules(game_state)

        if not active_ghosts or not capsules:
            return

        def dist_to_capsule(capsule):
            return self.get_maze_distance(my_pos, capsule)

        dist_to_near_ghost = min(self.get_maze_distance(my_pos, g) for g in active_ghosts)
        if dist_to_near_ghost <= self.GHOST_DANGER_RADIUS:
            reachable_c = [c for c in capsules if dist_to_capsule(c) < min(self.get_maze_distance(g, c) for g in active_ghosts)]
            if reachable_c:
                self.target_capsule = min(reachable_c, key=dist_to_capsule)

    def get_features(self, game_state, action):
        """We've split the computation of some of the features into other functions to make the code more clear and modular"""
        features = util.Counter()
        successor = self.get_successor(game_state, action)
        if action == Directions.STOP: features['stop'] = 1
        if self.trapped:
            return self.suicide_features(features, game_state, successor, action)
        if self.helping:
            return self.help_features(features, successor)
        my_state = game_state.get_agent_state(self.index)
        new_pos = successor.get_agent_state(self.index).get_position()
        dist_to_home = self.dist_to_home(new_pos)
        
        self.deposit_features(features, game_state, successor)
        ghost_blocks_home = self.ghost_features(features, game_state, successor, new_pos, dist_to_home)
        self.capsule_features(features, game_state, successor, new_pos)
        self.entry_features(features, new_pos)
        self.food_or_home_features(features, game_state, successor, my_state, new_pos, dist_to_home, ghost_blocks_home)
                           
        return features
    
    def help_features(self, features, successor):
        """Defensive features used while helping the defender"""
        my_succ = successor.get_agent_state(self.index)
        new_pos = my_succ.get_position()
        features['on_defense'] = 0 if my_succ.is_pacman else 1
        invaders = self.invaders(successor)
        features['num_invaders'] = len(invaders)
        if invaders:
            features['invader_distance'] = min(self.home_distance(new_pos, i) for i in invaders)
        else:
            features['home_duty'] = self.dist_to_home(new_pos)
        return features    
        
    def suicide_features(self, features, game_state, successor, action):
        """We use was_eaten to evaluate whether we've been eated or not, and since suicide has negative weight we reward the position near to ghosts in order to get killed"""
        new_pos = successor.get_agent_state(self.index).get_position()
        if self.was_eaten(self.index, game_state, successor):
            features['suicide'] = 0
        else:
            ghosts = self.active_ghosts(successor)
            if ghosts:
                features['suicide'] = min(self.get_maze_distance(new_pos, g) for g in ghosts)                   
        return features

    def deposit_features(self, features, game_state, successor):
        """We reward the positions in which a deposit has been finished"""
        my_state = game_state.get_agent_state(self.index)
        new = successor.get_agent_state(self.index)
        deposit = 1 if new.num_carrying < my_state.num_carrying else 0 #when in the current state, I carry some pelets, and in the new one I have less, it is because I deposited

        # we were eaten, not depositing
        if self.was_eaten(self.index, game_state, successor):
            deposit = 0
        
        features['deposit'] = deposit

    def ghost_features(self, features, game_state, successor, new_pos, dist_to_home):
        """We reward chasing the ghost when it's scared and discourage to get close to it when it's not scared"""
        features['ghost_scared_grade'] = 0
        features['dangerous_ghost_dist'] = 0

        # we look through all the ghosts and add their properties to grade
        ghost_blocks_home = False
        for i in self.get_opponents(game_state): #enemies
            g = successor.get_agent_state(i) #enemy state after my action
            now = game_state.get_agent_state(i) #enemy state now

            if g.is_pacman or g.get_position() is None:
                continue

            if now.scared_timer > 0 and self.was_eaten(i, game_state, successor):
                features['eat_scared_ghost'] = 1
                continue

            dist = self.get_maze_distance(new_pos, g.get_position())
            # if we can eat the nearest ghost we reward going to it
            if g.scared_timer > 0:
                features['ghost_scared_grade'] += dist
            #check if the ghost is blocking the path
            else:
                ghost_d_home = self.dist_to_home(g.get_position())
                if ghost_d_home < dist_to_home:
                    ghost_blocks_home = True
                #if the ghost is agressive and close we discourage approaching it
                if dist <= 3 and successor.get_agent_state(self.index).is_pacman: 
                    features['dangerous_ghost_dist'] += (3 - dist)
        return ghost_blocks_home

    def capsule_features(self, features, game_state, successor, new_pos):
        """Using target_capsule we reward eating a capsule when needed"""
        if self.target_capsule is not None:
            features['capsule_distance'] = self.get_maze_distance(new_pos, self.target_capsule)
        if len(self.get_capsules(successor)) < len(self.get_capsules(game_state)):
            features['eat_capsule'] = 1

    def entry_features(self, features, new_pos):
        """Reward going to the entry"""
        if self.entry is not None:
            features['entry_distance'] = self.get_maze_distance(new_pos, self.entry)

    def food_or_home_features(self, features, game_state, successor, my_state, new_pos, dist_to_home, ghost_blocks_home):
        """Reward going home after collecting 3 pellets, eating food and the distance to the food"""
        food_list = self.get_food(successor).as_list()
        if (my_state.num_carrying >= 3 and not ghost_blocks_home) or features['deposit']:
            #if we have 3 food, return home to deposit
            features['home_duty'] = dist_to_home
        else:
            features['successor_score'] = -len(food_list)  # self.get_score(successor)
            if not food_list: #if there is no more food
                features['home_duty'] = dist_to_home
            else:
                #search for the nearest food palet
                features['distance_to_food'] = min([self.get_maze_distance(new_pos, food) for food in food_list])

    def get_weights(self, game_state, action):
        return {'home_duty': -10,
                'deposit': 200,
                'successor_score': 110,
                'distance_to_food': -1,
                'ghost_scared_grade': -2,
                'dangerous_ghost_dist': -90,
                'eat_scared_ghost': 300,
                'suicide': -100,
                'stop': -1000,
                'capsule_distance': -60,
                'eat_capsule': 300,
                'entry_distance': -20,
                'on_defense': 100,
                'num_invaders': -1000,
                'invader_distance': -10}


class DefensiveReflexAgent(ReflexCaptureAgent):
    """
    A reflex agent that keeps its side Pacman-free. Again,
    this is to give you an idea of what a defensive agent
    could be like.  It is not the best or only way to make
    such an agent.
    """
    PATROL_RADIUS = 4
    PATROL_POINTS = 3
    SCARED_DISTANCE = 2

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.patrol_points = []
        self.patrol_idx = 0
        self.patrol_target = None
        self.last_eaten_food = None

    def choose_action(self, game_state):
        self.update_patrol(game_state)
        self.update_eaten_food(game_state)
        return super().choose_action(game_state)

    def update_patrol(self, game_state):
        frontier = self.home_border
        base_food = self.get_food_you_are_defending(game_state).as_list()
        
        #Calculate what area has more food density
        def food_concentration(point):
            food_sum = [1 for f in base_food if self.home_distance(point, f) <= self.PATROL_RADIUS]
            return sum(food_sum)

        points_ranked = sorted(frontier, key=food_concentration, reverse=True)
        # We assign only the first 3 points with most food density (PATROL_POINTS = 3)
        self.patrol_points = points_ranked[:self.PATROL_POINTS] 
        if not self.patrol_points:
            self.patrol_target = None

        self.patrol_idx = self.patrol_idx % len(self.patrol_points)
        my_pos = game_state.get_agent_state(self.index).get_position()
        #if it already checked the point, move to another one
        if self.home_distance(my_pos, self.patrol_points[self.patrol_idx]) <= 1:
            self.patrol_idx = (self.patrol_idx + 1) % len(self.patrol_points)
        self.patrol_target = self.patrol_points[self.patrol_idx]

    def update_eaten_food(self, game_state):
        my_pos = game_state.get_agent_position(self.index)
        if not self.invaders_somewhere(game_state):
            self.last_eaten_food = None
            return
        
        if self.last_eaten_food is not None and self.home_distance(my_pos, self.last_eaten_food) <= 1:
            self.last_eaten_food = None

        previous = self.get_previous_observation()
        if previous is None:
            return

        food_before = set(self.get_food_you_are_defending(previous).as_list()) 
        food_now = set(self.get_food_you_are_defending(game_state).as_list())
        eaten = food_before - food_now
        def distance_to_eaten(food):
            return self.home_distance(my_pos, food)
        if eaten:
            self.last_eaten_food = min(eaten, key=distance_to_eaten)
        
    def get_features(self, game_state, action):
        features = util.Counter()
        successor = self.get_successor(game_state, action)

        my_state = successor.get_agent_state(self.index)
        my_pos = my_state.get_position()

        # Computes whether we're on defense (1) or offense (0)
        features['on_defense'] = 1
        if my_state.is_pacman: features['on_defense'] = 0

        # Computes distance to invaders we can see
        invaders = self.invaders(successor)
        invaders_somewhere = self.invaders_somewhere(successor)
        features['num_invaders'] = len(invaders)
        
        my_capsules = self.get_capsules_you_are_defending(game_state)
        scared = game_state.get_agent_state(self.index).scared_timer > 0
        if invaders:
            dists = [self.home_distance(my_pos, i) for i in invaders]
            if scared:
                if min(dists) <= 1:
                    features['scared_too_close'] = 1
                features['scared_distance'] = abs(min(dists) - self.SCARED_DISTANCE)
            else:
                features['invader_distance'] = min(dists)
        
        elif invaders_somewhere and self.last_eaten_food is not None:
            features['eaten_food_distance'] = self.home_distance(my_pos, self.last_eaten_food)
        elif invaders_somewhere and my_capsules:
            dists = [self.home_distance(my_pos, c) for c in my_capsules]
            features['capsule_distance'] = min(dists)
        # if there are no invaders and you have not selected a target, choose one
        elif self.patrol_target is not None:
            features['patrol_distance'] = self.home_distance(my_pos, self.patrol_target)

        if scared and self.was_eaten(self.index, game_state, successor):
            features['death_distance'] = 1

        if action == Directions.STOP: features['stop'] = 1
        rev = Directions.REVERSE[game_state.get_agent_state(self.index).configuration.direction]
        if action == rev: features['reverse'] = 1

        return features

    def get_weights(self, game_state, action):
        return {'num_invaders': -1000, 
                'on_defense': 100, 
                'invader_distance': -10, 
                'stop': -100, 
                'reverse': -2,
                'patrol_distance': -10,
                'scared_distance': -10,
                'death_distance': -1000,
                'scared_too_close': -500,
                'capsule_distance': -10,
                'eaten_food_distance': -10}
