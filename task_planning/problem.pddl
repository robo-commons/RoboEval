(define (problem stack_two_blocks)
  (:domain stack_blocks)
  (:objects
    g1 - gripper
    b1 b2 - block
    table - place
  )
  (:init
    (clear b1)
    (clear b2)
    (on-table b1)
    (on-table b2)
    (handempty g1)
    (reachable g1 b1)
    (reachable g1 b2)
    (place-reachable g1 b1)
    (place-reachable g1 b2)
  )
  (:goal (and (on b1 b2)))
)
