import numpy as np
from HaifaEnv import HaifaEnv
from typing import List, Tuple
import heapdict



class BFSGAgent():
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
                    break
                if self.env.is_final_state(successor[0]):
                    close_queue[successor[0]] = (current_node[0], successor[1], action)
                    return (*self._search_path_to_target(close_queue, successor[0], self.env.get_initial_state()), expanded_nodes)
                open_queue.append((action, successor, current_node[0]))

        # The problem defined that there will always be a solution.
        raise IndexError("No solution found")
        
    def _search_path_to_target(self, close_queue: dict, last_state: int, start_state: int) -> Tuple[List[int], float]:
        total_cost = 0.0
        actions = []
        while last_state is not start_state:
            last_state, cost, action = close_queue[last_state]
            actions.append(action)
            total_cost += cost
        return (actions[::-1], total_cost)

    def search(self, env: HaifaEnv) -> Tuple[List[int], float, int]:
        self.env = env
        self.env.reset()

        start_state = self.env.get_initial_state()
        if self.env.is_final_state(start_state):
            return ([], 0.0, 0)
        
        # open and close queues, with full context to be used for finding the solution path and total_cost.
        open_queue = [(None, [start_state, 0, False], None)] # action, [state, cost, terminated], father
        close_queue = {} # state -> father, cost, action
        
        return self._search_loop(open_queue, close_queue)


class GreedyAgent():
  
    def __init__(self) -> None:
        raise NotImplementedError

    def search(self, env: HaifaEnv) -> Tuple[List[int], float, int]:
        raise NotImplementedError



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

