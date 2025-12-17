from random import randint


class Axon:
    weight: float
    def __init__(self, root):
        self.root = root
        self.weight = randint(-50,50)/100