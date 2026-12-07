from typing import List, Tuple, Dict, Any

# Minimal plan skeleton for StackTwoBlocks using only Pick and Place
Predicate = Tuple[str, Tuple[str, ...]]


def parse_pddl_like() -> Tuple[Dict[str, List[str]], List[Predicate], List[Predicate]]:
    objects = {
        'gripper': ['g1'],
        'block': ['b1', 'b2'],
        'place': ['table'],
    }
    init = [
        ('clear', ('b1',)),
        ('clear', ('b2',)),
        ('on-table', ('b1',)),
        ('on-table', ('b2',)),
        ('handempty', ('g1',)),
    ]
    goal = [('on', ('b1', 'b2'))]
    return objects, init, goal


def plan(initial_state: List[Predicate], goal: List[Predicate]) -> List[Tuple[str, Tuple[str, ...]]]:
    # For this demo, return a fixed two-step plan matching the goal on(b1,b2)
    if goal == [('on', ('b1', 'b2'))]:
        return [('pick', ('g1', 'b1')), ('place-on', ('g1', 'b1', 'b2'))]
    raise RuntimeError('Unsupported goal for demo planner')


if __name__ == '__main__':
    objects, init, goal = parse_pddl_like()
    plan_seq = plan(init, goal)
    print('Plan:', plan_seq)
