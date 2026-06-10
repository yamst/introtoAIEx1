import numpy as np
from HaifaEnv import HaifaEnv
from typing import List, Tuple
import heapdict


class SearchAgent():
    def __init__(self) -> None:
        pass

    PASSWAY_COST = 100 # Assuming for now tht passway cost is always 100.

    def _search_path_to_target(self, close_queue: dict, last_state: int, start_state: int) -> Tuple[List[int], float]:
        # Assumes close_queue is state -> (father, cost, action[, ...]).
        total_cost = 0.0
        actions = []
        while last_state is not start_state:
            last_state, cost, action = close_queue[last_state][0:3]
            actions.append(action)
            total_cost += cost
        return (actions[::-1], total_cost)
    
    def _haifa_heuristic(self, state: int) -> Tuple[float, int]:
        # Haifa Heuristic function implementation. Returns (h, state) tuple. state is used as a tie-breaker.
        row, col = self.env.to_row_col(state)
        l1_distance = self.env.nrow + self.env.ncol # Upper bound.

        goals = self.env.goals
        assert goals, "There should be at least one target state - given."

        for goal in goals:
            goal_row, goal_col = self.env.to_row_col(goal)
            distance = abs(row - goal_row) + abs(col - goal_col)
            if distance < l1_distance:
                l1_distance = distance
        
        return (min(l1_distance, self.PASSWAY_COST), state)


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
    
    def __init__(self) -> None:
        self.env = None

    def search(self, env: HaifaEnv) -> Tuple[List[int], float, int]:
        # Searches for a path to target based on the Haifa Heuristic. Returns: actions, total cost, # expanded nodes.
        self.env = env
        self.env.reset()

        start_state = self.env.get_initial_state()
        # headpict open queue, with state as key, and value: (h, state, action, cost, terminated, father).
        # h and state deterministically deem the order of expansion. Action is used for path retrieval.
        open_queue = heapdict.heapdict()
        open_queue[start_state] = *self._haifa_heuristic(start_state), None, 0, False, None
        close_queue = {} # state -> father, cost, action

        expanded_nodes = 0
        while open_queue:
            # Extract state and relevant info from the open queue and add to the close queue.
            h, state, action, cost, terminated, father = open_queue.popitem()[1]
            close_queue[state] = (father, cost, action)

            if self.env.is_final_state(state):
                return (*self._search_path_to_target(close_queue, state, start_state), expanded_nodes)
            expanded_nodes += 1
            if terminated:
                continue

            for new_action, new_successor in self.env.succ(state).items():
                new_action, new_state, new_cost, new_terminated = new_action, *new_successor
                if new_state in close_queue or new_state in open_queue:
                    continue
                open_queue[new_state] = *self._haifa_heuristic(new_state), new_action, new_cost, new_terminated, state

        # The problem defined that there will always be a solution.
        raise IndexError("No solution found")


class AStarEpsilonAgent(SearchAgent):
    def __init__(self):
        self.env = None

    def _top_of_focal(self, open_queue: heapdict.heapdict, epsilon: float):
        # Pops the full information for the state with lowest heuristic amongst the focal states.
        minimum_f = open_queue.peekitem()[1]
        focal_states = [state for state, f_value in open_queue.items() if f_value <= (1 + epsilon) * minimum_f]
        
        assert focal_states, "The minimal f item is always present"
        focal_heuristics = [self._haifa_heuristic(state)[0] for state in focal_states]
        minimum_focal_h = min(focal_heuristics)
        minimum_focal_state_index = focal_heuristics.index(minimum_focal_h)
        
        state_to_pop = focal_states[minimum_focal_state_index]
        return state_to_pop

    def search(self, env: HaifaEnv, epsilon: float = None): 
        # Searches for a path to target based on the Haifa Heuristic. Returns: actions, total cost, # expanded nodes.
        self.env = env
        self.env.reset()

        start_state = self.env.get_initial_state()
        # headpict open queue, with state as key, and value: f
        # h and state deterministically deem the order of expansion. Action is used for path retrieval.
        open_queue = heapdict.heapdict()
        h = self._haifa_heuristic(start_state)[0]
        open_queue[start_state] = h/2
        open_queue_info = {} # state -> state, action, cost, terminated, father, total cost).
        open_queue_info[start_state] = start_state, None, 0, False, None, 0
        close_queue = {} # state -> father, cost, action, total_cost
        all_expanded = {} # Same structure as close_queue but without removing nodes that need to be re-expanded.

        expanded_nodes = 0
        while open_queue:
            # Extract state and relevant info from the open queue and add to the close queue.
            state_to_pop = self._top_of_focal(open_queue, epsilon)
            open_queue.pop(state_to_pop)
            state, action, cost, terminated, father, total_cost = open_queue_info.pop(state_to_pop)
            close_queue[state] = (father, cost, action, total_cost)
            all_expanded[state] = (father, cost, action, total_cost)

            if self.env.is_final_state(state):
                return (*self._search_path_to_target(all_expanded, state, start_state), expanded_nodes)
            expanded_nodes += 1
            if terminated:
                continue

            for new_action, new_successor in self.env.succ(state).items():
                new_action, new_state, new_cost, new_terminated = new_action, *new_successor

                new_f = (total_cost + new_cost + self._haifa_heuristic(new_state)[0]) / 2
                if new_state not in close_queue and new_state not in open_queue:
                    open_queue[new_state] = new_f
                    open_queue_info[new_state] = new_state, new_action, new_cost, new_terminated, state, total_cost + new_cost
                elif new_state in close_queue and new_cost + total_cost < close_queue[new_state][3]:
                    close_queue.pop(new_state)
                    open_queue[new_state] = new_f
                    open_queue_info[new_state] = new_state, new_action, new_cost, new_terminated, state, total_cost + new_cost
                elif new_state in open_queue and new_cost + total_cost < open_queue_info[new_state][5]:
                    open_queue[new_state] = new_f
                    open_queue_info[new_state] = new_state, new_action, new_cost, new_terminated, state, total_cost + new_cost

        # The problem defined that there will always be a solution.
        raise IndexError("No solution found") 


class AStarAgent(AStarEpsilonAgent):
    
    def __init__(self):
        super().__init__()

    def search(self, env: HaifaEnv) -> Tuple[List[int], float, int]:
        return super().search(env, epsilon=0)

