# Secondary.py
import numpy as np

class Secondary():
    # Just treat this as a Schwarzschild Black Hole
    def __init__(self, mass):
        self.inputs = [mass]
        self.label = f"-mu{mass:3E}"
        self.mass = [mass]
        self.index = [0]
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
        dct = {"body_ix": self.index,
               "mu": self.mass,
               "body_radius": self.radius}
        return dct

class KerrHole(Secondary):
    def __init__(self, mass, spin, orientation=None):
        super().__init__(mass)
        self.inputs.extend([spin, orientation])
        self.label += f"a_sub{spin}"
        self.spin = [spin]
        self.radius = [(1 + (1 - spin**2)**0.5) * mass]
        if orientation is None:
            self.orientation = [np.array([0.0, 0.0, 1.0])]
        else:
            self.orientation = [np.array(orientation)/np.linalg.norm(orientation)]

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