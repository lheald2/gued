"""Grid helpers."""




def get_2d_matrix(x, y):
    # an easy way to set whatever matrix you want
    d = []
    for i in range(x):
        d.append([])
        for j in range(y):
            d[i].append(0)
    return d


def get_3d_matrix(x, y, z):
    # an easy way to set whatever matrix you want
    matrix3d = []
    for i in range(x):
        matrix3d.append([])
        for j in range(y):
            matrix3d[i].append([])
            for k in range(z):
                matrix3d[i][j].append(0)
    return matrix3d
