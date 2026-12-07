# Round p: geometry PASS summary

Geometric PASS != physical feasibility != executability. Counts are per tested candidate.

## Scene 0000

| gripper | target | tested | geometry PASS | first failing gate (top 3) |
|---|---|---|---|---|
| OnRobot_2FG7 | Pliers_001 | 150 | 80 | environment 64, target_body 6 |
| OnRobot_2FG7 | Pliers_002 | 150 | 0 | environment 128, target_body 22 |
| OnRobot_2FG7 | Rachet_001 | 150 | 15 | environment 124, target_body 9, closure 2 |
| OnRobot_2FG7 | Screwdriver_001 | 150 | 12 | environment 136, target_body 2 |
| OnRobot_RG2 | Pliers_001 | 150 | 50 | environment 68, closure 28, approach 4 |
| OnRobot_RG2 | Pliers_002 | 150 | 8 | environment 140, closure 2 |
| OnRobot_RG2 | Rachet_001 | 150 | 8 | environment 140, approach 2 |
| OnRobot_RG2 | Screwdriver_001 | 150 | 13 | environment 127, closure 7, approach 3 |
| OnRobot_RG6 | Pliers_001 | 150 | 58 | environment 68, closure 22, approach 2 |
| OnRobot_RG6 | Pliers_002 | 150 | 12 | environment 138 |
| OnRobot_RG6 | Rachet_001 | 150 | 11 | environment 137, closure 2 |
| OnRobot_RG6 | Screwdriver_001 | 150 | 10 | environment 132, closure 4, approach 4 |

## Scene 0001

| gripper | target | tested | geometry PASS | first failing gate (top 3) |
|---|---|---|---|---|
| OnRobot_2FG7 | Pliers_001 | 150 | 0 | environment 118, target_body 32 |
| OnRobot_2FG7 | Pliers_002 | 150 | 22 | environment 116, target_body 12 |
| OnRobot_2FG7 | Rachet_001 | 150 | 0 | environment 150 |
| OnRobot_2FG7 | Screwdriver_001 | 150 | 68 | environment 68, approach 8, target_body 6 |
| OnRobot_RG2 | Pliers_001 | 150 | 6 | environment 142, closure 2 |
| OnRobot_RG2 | Pliers_002 | 150 | 40 | environment 110 |
| OnRobot_RG2 | Rachet_001 | 150 | 10 | environment 134, approach 4, closure 2 |
| OnRobot_RG2 | Screwdriver_001 | 150 | 28 | environment 122 |
| OnRobot_RG6 | Pliers_001 | 150 | 0 | environment 148, closure 2 |
| OnRobot_RG6 | Pliers_002 | 150 | 39 | target_body 54, environment 53, closure 4 |
| OnRobot_RG6 | Rachet_001 | 150 | 8 | environment 139, closure 2, approach 1 |
| OnRobot_RG6 | Screwdriver_001 | 150 | 30 | environment 120 |

## Scene 0002

| gripper | target | tested | geometry PASS | first failing gate (top 3) |
|---|---|---|---|---|
| OnRobot_2FG7 | Pliers_001 | 150 | 0 | environment 142, target_body 8 |
| OnRobot_2FG7 | Pliers_002 | 150 | 5 | environment 123, target_body 22 |
| OnRobot_2FG7 | Rachet_001 | 150 | 0 | environment 150 |
| OnRobot_2FG7 | Screwdriver_001 | 150 | 10 | environment 138, target_body 2 |
| OnRobot_RG2 | Pliers_001 | 150 | 9 | environment 140, closure 1 |
| OnRobot_RG2 | Pliers_002 | 150 | 4 | environment 140, approach 4, closure 2 |
| OnRobot_RG2 | Rachet_001 | 150 | 5 | environment 140, approach 5 |
| OnRobot_RG2 | Screwdriver_001 | 150 | 10 | environment 134, closure 4, approach 2 |
| OnRobot_RG6 | Pliers_001 | 150 | 12 | environment 136, closure 2 |
| OnRobot_RG6 | Pliers_002 | 150 | 0 | environment 140, approach 8, closure 2 |
| OnRobot_RG6 | Rachet_001 | 150 | 10 | environment 134, approach 4, closure 2 |
| OnRobot_RG6 | Screwdriver_001 | 150 | 9 | environment 133, closure 6, approach 2 |

## Scene 0007

| gripper | target | tested | geometry PASS | first failing gate (top 3) |
|---|---|---|---|---|
| OnRobot_2FG7 | Pliers_001 | 150 | 0 | environment 140, target_body 10 |
| OnRobot_2FG7 | Pliers_002 | 150 | 8 | environment 136, target_body 6 |
| OnRobot_2FG7 | Rachet_001 | 150 | 6 | environment 144 |
| OnRobot_2FG7 | Screwdriver_001 | 150 | 76 | environment 52, target_body 20, approach 2 |
| OnRobot_RG2 | Pliers_001 | 150 | 13 | environment 69, closure 65, approach 3 |
| OnRobot_RG2 | Pliers_002 | 150 | 59 | environment 75, closure 16 |
| OnRobot_RG2 | Rachet_001 | 150 | 13 | environment 126, closure 11 |
| OnRobot_RG2 | Screwdriver_001 | 150 | 76 | environment 50, closure 15, approach 9 |
| OnRobot_RG6 | Pliers_001 | 150 | 14 | environment 100, closure 36 |
| OnRobot_RG6 | Pliers_002 | 150 | 65 | environment 82, closure 3 |
| OnRobot_RG6 | Rachet_001 | 150 | 19 | environment 125, closure 6 |
| OnRobot_RG6 | Screwdriver_001 | 150 | 57 | environment 81, approach 8, closure 4 |

## Totals

- target x gripper x scene combinations: 48
- with >=1 geometry PASS (coverage): 40
- geometry PASS total: 1008
- first failing gate over all non-PASS: {'environment': 5652, 'closure': 254, 'target_body': 211, 'approach': 75}
