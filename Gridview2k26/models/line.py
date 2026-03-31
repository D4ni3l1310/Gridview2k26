
class Line:
    def __init__(self, from_node, to_node, max_power_kw, loss_factor=0.0):
        self.from_node = from_node
        self.to_node = to_node
        self.max_power_kw = max_power_kw
        self.loss_factor = loss_factor