#!/usr/bin/env bash
# Demonstrations by the scripted teachers (CPU). Every set is deterministic
# given its seed namespace.
source "$(dirname "$0")/lib.sh"

# one instruction: "put the red block on the cyan tile / the pedestal"
demos $D/place          commanded     3000 demos/r8/f5     trained teacher:auto4_v2
# the same from near-miss starts (the object already close to its goal)
demos $D/near_miss      commanded_rec  600 demos/r8/f5rec  trained teacher:auto4_v2
# the instructed object starts on top of the pedestal
demos $D/ped_start      commanded      400 r9o_onped       trained teacher:auto4_v3 --arrange onped
# stacking: "put the ball on the red block", fresh and awkward starts
demos $D/stack          commanded     1200 demos/r9t/stack        stack teacher:auto4_v3
demos $D/stack_parked   commanded      134 demos/r9t/stack_parked stack teacher:auto4_v3 --arrange parked
demos $D/stack_wall     commanded      133 demos/r9t/stack_wall   stack teacher:auto4_v3 --arrange wall
demos $D/stack_onped    commanded      133 demos/r9t/stack_onped  stack teacher:auto4_v3 --arrange onped
# unstacking: the instructed object starts on top of the other one
demos $D/unstack        commanded      400 demos/r9t/top          trained teacher:auto4_v3 --arrange top

# for the language layer only: two instructions in a row, the pairings the
# policy never trains on, and its validation and test sets
A=$D/language
demos $A/two            commanded2    2400 demos/r8/f5x2           trained teacher:auto4x2_v2
demos $A/never          commanded      800 demos/r8/lang_nt/f5     heldout teacher:auto4_v2
demos $A/never_near     commanded_rec  160 demos/r8/lang_nt/f5rec  heldout teacher:auto4_v2
demos $A/never_two      commanded2     600 demos/r8/lang_nt/f5x2   heldout teacher:auto4x2_v2
demos $A/stack_two      commanded2     800 demos/r9t/lang_stack_x2 stack   teacher:auto4x2_v2
suite $A/dev            f5_dev_v1        teacher:auto4_v2
suite $A/dev_two        f5x2_dev_v1      teacher:auto4x2_v2
demos $A/dev_stack      commanded      200 r9t/lang_dev/stack      stack teacher:auto4_v3
demos $A/dev_stack_two  commanded2     100 r9t/lang_dev/stack_x2   stack teacher:auto4x2_v2
suite $A/test_two       f5x2_heldout_v1  teacher:auto4x2_v2
demos $A/test_stack_two commanded2     300 r9t/lang_test/stack_x2  stack teacher:auto4x2_v2
