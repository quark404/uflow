"""Choose equivalent rotation vectors continuously within an action window."""

import numpy as np


def unwrap_eef7_window(actions, valid):
    output = np.array(actions, copy=True)
    for offset in range(0, output.shape[1], 7):
        previous = None
        for index in range(len(output)):
            if not valid[index, offset:offset + 7].all():
                previous = None
                continue
            vector = output[index, offset + 3:offset + 6].astype(np.float64)
            angle = np.linalg.norm(vector)
            if previous is not None:
                if angle > 0:
                    axis = vector / angle
                    turns = np.rint((np.dot(previous, axis) - angle) / (2 * np.pi))
                    vector = axis * (angle + 2 * np.pi * turns)
                elif np.linalg.norm(previous) > 0:
                    previous_angle = np.linalg.norm(previous)
                    vector = previous / previous_angle * (2 * np.pi * np.rint(previous_angle / (2 * np.pi)))
                output[index, offset + 3:offset + 6] = vector
            previous = vector
    return output
