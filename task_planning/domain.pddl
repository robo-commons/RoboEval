(define (domain stack_blocks)
  (:requirements :strips :typing)
  (:types block gripper place)

  (:predicates
    (clear ?x - block)
    (on-table ?x - block)
    (on ?x - block ?y - block)
    (holding ?g - gripper ?x - block)
    (handempty ?g - gripper)
    (reachable ?g - gripper ?x - block)
    (place-reachable ?g - gripper ?p - place)
  )

  (:action move-to
    :parameters (?g - gripper ?x - block)
    :precondition (reachable ?g ?x)
    :effect (and)
  )

  (:action pick
    :parameters (?g - gripper ?x - block)
    :precondition (and (handempty ?g) (clear ?x) (on-table ?x) (reachable ?g ?x))
    :effect (and (holding ?g ?x) (not (on-table ?x)) (not (handempty ?g)))
  )

  (:action place-on
    :parameters (?g - gripper ?x - block ?y - block)
    :precondition (and (holding ?g ?x) (clear ?y) (place-reachable ?g ?y))
    :effect (and (on ?x ?y) (clear ?x) (handempty ?g) (not (holding ?g ?x)) (not (clear ?y)))
  )

  (:action put-down
    :parameters (?g - gripper ?x - block)
    :precondition (and (holding ?g ?x) (place-reachable ?g ?x))
    :effect (and (on-table ?x) (clear ?x) (handempty ?g) (not (holding ?g ?x)))
  )
)
