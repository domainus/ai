"""Postfix program alphabet shared by the policy and public data producer."""

SLOTS = 8
STEPS = 2*SLOTS-1
ADD, SUB, MUL, DIV = range(SLOTS, SLOTS+4)
ACTIONS = SLOTS+4
PAD, GO, TARGET, NUMBERS = range(ACTIONS, ACTIONS+4)
DIGIT, CARD = 16, 32
VOCAB = 144
PREFIX = 1+3+1+SLOTS+1
CONTEXT = PREFIX+STEPS-1
