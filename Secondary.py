# Secondary.py
import numpy as np

class Secondary():
    def __init__(self, mass):
        self.inputs = [mass]
        self.label = f"-mu{mass:3E}"
        self.mass = [mass]
        self.index = [0]

    def cross_section(self):
        return 0

    def update(self, index, dm=None):
        return True

    def final_output(self):
        dct = {"body_ix": self.index,
                "mu": self.mass}
        return dct

class SchwarzschildBH(Secondary):
    # Just treat this as a Schwarzschild Black Hole
    def __init__(self, mass):
        super().__init__(mass)
        self.label = self.label
        self.radius = [2 * mass]

    def cross_section(self):
        return 4 * np.pi * (self.radius[-1])**2

    def update(self, index, dm=None):
        if dm is None:
            return False
        self.index.append(index)
        self.mass.append(self.mass[-1] + dm)
        self.radius.append(2 * self.mass[-1])
        return True

    def final_output(self):
        dct = super().final_output()
        dct["body_radius"] = self.radius
        return dct

class KerrBH(SchwarzschildBH):
    def __init__(self, mass, spin, orientation=None):
        super().__init__(mass)
        self.inputs.extend([spin, orientation])
        self.spin = [spin]
        self.radius = [(1 + (1 - spin**2)**0.5) * mass]
        if orientation is None:
            self.orientation = [np.array([0.0, 0.0, 1.0])]
        else:
            self.orientation = [np.array(orientation)/np.linalg.norm(orientation)]
        rho = np.linalg.norm(self.orientation[:2])
        ori_angs = np.rad2deg([np.arctan2(rho, self.orientation[2]), np.arctan2(self.orientation[1], self.orientation[0])])
        self.label += f"a_sub{spin}ori{np.round(ori_angs[0])}_{np.round(ori_angs[1])}"

    def update(self, index, dm=None, dspin=None, dori=None):
            if dm is None:
                if dspin is None:
                    if dori is None:
                        return False
            self.index.append(index)
            self.mass.append(self.mass[-1] + (dm or 0.0))
            # Dealing with how to change spin and orientation might be more complicated
            # Than just adding stuff - deal with this later, but placeholder for now
            self.radius.append((1 + (1 - self.spin[-1]**2)**0.5) * self.mass[-1])
            return True

    def final_output(self):
        dct = super().final_output()
        dct["body_spin"] = self.spin
        dct["body_orientation"] = self.orientation
        return dct
    

BODY_TYPES = {
    "schwarz": SchwarzschildBH,
    "kerr": KerrBH,
    #"polytrope": Polytrope
}

def make_secondary(body_type=None, **kwargs):
    # Infer the body type if none is explicitly provided
    if body_type is None:
        if "polytropic_index" in kwargs:
            body_type = "polytrope"

        elif "spin" in kwargs:
            body_type = "kerr"

        else:
            body_type = "schwarz"

    # Retrieve the appropriate class
    if body_type not in BODY_TYPES:
        raise ValueError(f"Unknown body type: {body_type}")

    return BODY_TYPES[body_type](**kwargs)

