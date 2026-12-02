import contextlib
import csv
import os
import warnings

import numpy as np


def read_csv_positions(fn):
    """Read positions from a .csv file.

    Parameters
    ------------
    fn: str
        Name of csv file

    Returns
    --------
    type: list
        Type of position in each row ('Generic', 'Fiducial', 'Electrode', 'ReferenceElectrode' or
        'Coil')

    coordinates: list
        Coordinates in each row

    extra: list
        extra coordinates in each row (eg: electrode axes)

    name: list
        Name of position

    extra_cols: list
        Any extra information stored in the columns

    header: str
        Any information in the header

    """
    with open(os.path.expanduser(fn), newline="") as f:
        rows = list(csv.reader(f))

    if len(rows[-1]) < 4:
        raise ValueError("Each row of the CSV file needs a type and three coordinates")

    try:
        float(rows[0][1])
        header = []
    except ValueError:
        header = rows.pop(0)

    type_ = []
    extra = []
    name = []
    extra_cols = []
    kept_rows = []
    for r in rows:
        t = r[0]
        if t == "Fiducial" or len(r) == 4:
            name.append(r[4] if len(r) >= 5 else None)
            extra_cols.append(r[5:] if len(r) > 5 else None)
            extra.append(None)
        elif t in ("Electrode", "ReferenceElectrode"):
            axis_point = None
            if len(r) >= 7:
                with contextlib.suppress(ValueError):
                    axis_point = np.array(r[4:7], float)
            extra.append(axis_point)
            # Without an axis point, the name follows the coordinates
            offset = 4 if axis_point is None else 7
            name.append(r[offset] if len(r) > offset else None)
            extra_cols.append(r[offset + 1 :] if len(r) > offset + 1 else None)
        else:
            warnings.warn(f"Unrecognized column type: {t}", stacklevel=2)
            continue
        type_.append(t)
        kept_rows.append(r)

    try:
        coordinates = np.array([r[1:4] for r in kept_rows], dtype=float)
    except ValueError as e:
        raise ValueError("Could not read coordinates from CSV file") from e

    return type_, coordinates, extra, name, extra_cols, header


def write_csv_positions(filename, types, coordinates, name, extra=None, extra_cols=None, header=None):
    """Write positions to a .csv file.

    Parameters
    ------------
    filename: str
        Name of csv file
    types: list
        Type of position in each row ('Generic', 'Fiducial', 'Electrode', 'ReferenceElectrode' or
        'Coil')
    coordinates: numpy array
        Coordinates in each row
    name: list
        Name of position
    extra: list
        extra coordinates in each row (eg: electrode axes)
    extra_cols: list
        Any extra information stored in the columns
    header: str
        Any information in the header

    """
    n = len(types)
    if extra is None:
        extra = [None] * n
    if not extra_cols:
        extra_cols = [None] * n

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(header)
        for t, c, e, nm, e_c in zip(types, coordinates.tolist(), extra, name, extra_cols, strict=True):
            writer.writerow([t, *c, *([] if e is None else e.tolist()), *([nm] if nm else []), *(e_c or [])])
