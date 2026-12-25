"""Second factorial in the score r^T(e+n) of the cross-attention read."""

from inductive import net

ROUTES = ("route_edge", "route_node", "route_shared_edge", "route_shared")


def constant(module, args):
    return (args[0] * 0,)


class Route(net.Model):
    def __init__(self, name):
        super().__init__("joint")
        if name not in ROUTES and name != "route_null":
            raise ValueError(name)
        self.name = name
        if name in ("route_edge", "route_shared_edge", "route_null"):
            self.node_k.register_forward_hook(net.mute)
        if name in ("route_node", "route_null"):
            self.edge_k.register_forward_hook(net.mute)
        if name in ("route_shared", "route_shared_edge"):
            self.route.register_forward_pre_hook(constant)
