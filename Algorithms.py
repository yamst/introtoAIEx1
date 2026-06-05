import numpy as np
from HaifaEnv import HaifaEnv
from typing import List, Tuple
import heapdict


class SearchAgent():
    def __init__(self) -> None:
        pass

    def _search_path_to_target(self, close_queue: dict, last_state: int, start_state: int) -> Tuple[List[int], float]:
        total_cost = 0.0
        actions = []
        while last_state is not start_state:
            last_state, cost, action = close_queue[last_state]
            actions.append(action)
            total_cost += cost
        return (actions[::-1], total_cost)


class BFSGAgent(SearchAgent):
    def __init__(self) -> None:
        self.env = None

    def _search_loop(self, open_queue: List, close_queue: dict) -> Tuple[List[int], float, int]:
        expanded_nodes = 0
        while open_queue:
            # Extract state and relevant info from the open queue and add to the close queue.
            current_action, current_node, father = open_queue.pop(0)
            close_queue[current_node[0]] = (father, current_node[1], current_action)
            expanded_nodes += 1

            if current_node[2]:
                # If terminated, it is necessarily a hole since target states are not expanded. No successors.
                continue
            for action, successor in self.env.succ(current_node[0]).items():
                if successor[0] in close_queue or successor in [state[1] for state in open_queue]:
                    continue
                if self.env.is_final_state(successor[0]):
                    close_queue[successor[0]] = (current_node[0], successor[1], action)
                    return (*self._search_path_to_target(close_queue, successor[0], self.env.get_initial_state()), expanded_nodes)
                open_queue.append((action, successor, current_node[0]))

        # The problem defined that there will always be a solution.
        raise IndexError("No solution found")


    def search(self, env: HaifaEnv) -> Tuple[List[int], float, int]:
        # Searches for the shortest path to target. Returns: actions, total cost, number of expanded nodes.
        self.env = env
        self.env.reset()

        start_state = self.env.get_initial_state()
        if self.env.is_final_state(start_state):
            return ([], 0.0, 0)
        
        # open and close queues, with full context to be used for finding the solution path and total_cost.
        open_queue = [(None, [start_state, 0, False], None)] # action, [state, cost, terminated], father
        close_queue = {} # state -> father, cost, action
        
        return self._search_loop(open_queue, close_queue)


class GreedyAgent(SearchAgent):
    
    PASSWAY_COST = 100 # Assuming for now tht passway cost is always 100.
    def __init__(self) -> None:
        self.env = None

    def _haifa_heuristic(self, state: int) -> Tuple[float, int]:
        # Haifa Heuristic function implementation. Returns (h, state) tuple. state is used as a tie-breaker.
        row, col = self.env.to_row_col(state)
        l1_distance = self.env.rows + self.env.cols # Upper bound.

        goals = self.env.goals
        assert goals, "There should be at least one target state - given."

        for goal in goals:
            goal_row, goal_col = self.env.to_row_col(goal)
            distance = abs(row - goal_row) + abs(col - goal_col)
            if distance < l1_distance:
                l1_distance = distance
        
        return (min(l1_distance, self.PASSWAY_COST), state)

    def search(self, env: HaifaEnv) -> Tuple[List[int], float, int]:
        # Searches for a path to target based on the Haifa Heuristic. Returns: actions, total cost, # expanded nodes.
        self.env = env
        self.env.reset()

        start_state = self.env.get_initial_state()
        # headpict open queue, with state as key, and value: (h, state, action, cost, terminated, father).
        # h and state deterministically deem the order of expansion. Action is used for path retrieval.
        open_queue = heapdict.heapdict()
        open_queue[start_state] = *self._haifa_heuristic(start_state), None, 0, False
        close_queue = {} # state -> father, cost, action

        expanded_nodes = 0
        while open_queue:
            # Extract state and relevant info from the open queue and add to the close queue.
            h, state, action, cost, terminated, father = open_queue.popitem()[1]
            close_queue[state] = (father, cost, action)
            expanded_nodes += 1

            if self.env.is_final_state(state):
                return (*self._search_path_to_target(close_queue, state, start_state), expanded_nodes)
            if terminated:
                continue

            for new_action, new_successor in self.env.succ(state).items():
                new_action, new_state, new_cost, new_terminated = new_action, *new_successor
                if new_state in close_queue or new_state in open_queue:
                    continue
                open_queue[new_state] = *self._haifa_heuristic(new_state), new_action, cost + new_cost, new_terminated, state

        # The problem defined that there will always be a solution.
        raise IndexError("No solution found")


class AStarEpsilonAgent():
    def __init__(self):
        raise NotImplementedError
        
    def h_focal(self, state: int) -> float: # heuristic for focal list (you don't have to use it)
        pass

    def search(self, env: HaifaEnv, epsilon: float = None): 
        raise NotImplementedError  



class AStarAgent():
    
    def __init__(self):
        raise NotImplementedError

    def search(self, env: HaifaEnv) -> Tuple[List[int], float, int]:
        raise NotImplementedError 

