import numpy as np


def find_projection(pts2d, pts3d):
    """
    Computes camera projection matrix M that goes from world 3D coordinates
    to 2D image coordinates.

    [u v 1]^T === M [x y z 1]^T

    Where (u,v) are the 2D image coordinates and (x,y,z) are the world 3D
    coordinates

    Inputs:
    - pts2d: Numpy array of shape (N,2) giving 2D image coordinates
    - pts3d: Numpy array of shape (N,3) giving 3D world coordinates

    Returns:
    - P: Numpy array of shape (3,4) giving the camera projection matrix P

    """
    M = None
    ###########################################################################
    # TODO: Your code here                                                    #
    ###########################################################################
    
    N = pts2d.shape[0]
    
    # Construct the A matrix for linear system A*m = 0
    A = np.zeros((2*N, 12))
    
    for i in range(N):
        X, Y, Z = pts3d[i]
        u, v = pts2d[i]
        
        # First equation: u*(m20*X + m21*Y + m22*Z + m23) = m00*X + m01*Y + m02*Z + m03
        # Rearranged: m00*X + m01*Y + m02*Z + m03 - u*m20*X - u*m21*Y - u*m22*Z - u*m23 = 0
        A[2*i, 0] = X
        A[2*i, 1] = Y
        A[2*i, 2] = Z
        A[2*i, 3] = 1
        A[2*i, 8] = -u * X
        A[2*i, 9] = -u * Y
        A[2*i, 10] = -u * Z
        A[2*i, 11] = -u
        
        # Second equation: v*(m20*X + m21*Y + m22*Z + m23) = m10*X + m11*Y + m12*Z + m13
        # Rearranged: m10*X + m11*Y + m12*Z + m13 - v*m20*X - v*m21*Y - v*m22*Z - v*m23 = 0
        A[2*i+1, 4] = X
        A[2*i+1, 5] = Y
        A[2*i+1, 6] = Z
        A[2*i+1, 7] = 1
        A[2*i+1, 8] = -v * X
        A[2*i+1, 9] = -v * Y
        A[2*i+1, 10] = -v * Z
        A[2*i+1, 11] = -v
    
    # Solve A*m = 0 using SVD
    # The solution is the last column of V (corresponding to smallest singular value)
    U, S, Vt = np.linalg.svd(A)
    m = Vt[-1, :]
    
    # Reshape to 3x4 matrix
    M = m.reshape(3, 4)
    
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return M


def compute_reprojection_error(pts2d, pts3d, M):
    """
    Compute the average reprojection error between projected 3D points and actual 2D points
    """
    N = pts2d.shape[0]
    total_error = 0.0
    
    for i in range(N):
        # Convert 3D point to homogeneous coordinates [x, y, z, 1]
        X_homo = np.array([pts3d[i, 0], pts3d[i, 1], pts3d[i, 2], 1.0])
        
        # Project to 2D homogeneous coordinates
        p_proj_homo = M @ X_homo
        
        # Convert from homogeneous to Cartesian coordinates
        if abs(p_proj_homo[2]) > 1e-10:
            p_proj = p_proj_homo[:2] / p_proj_homo[2]
        else:
            p_proj = p_proj_homo[:2]
        
        # Compute Euclidean distance between actual and projected point
        actual_point = pts2d[i]
        error = np.sqrt((p_proj[0] - actual_point[0])**2 + (p_proj[1] - actual_point[1])**2)
        total_error += error
    
    return total_error / N


if __name__ == '__main__':
    # Load data from task1 folder
    pts2d = np.loadtxt("data/task1/pts2d.txt")
    pts3d = np.loadtxt("data/task1/pts3d.txt")
    
    print(f"Loaded {len(pts2d)} 2D points and {len(pts3d)} 3D points")
    print(f"2D points shape: {pts2d.shape}")
    print(f"3D points shape: {pts3d.shape}")
    print("\n")
    
    # Estimate projection matrix
    M = find_projection(pts2d, pts3d)
    
    print("Estimated Projection Matrix M:")
    for i in range(3):
        print(f"[{M[i, 0]:.6f}, {M[i, 1]:.6f}, {M[i, 2]:.6f}, {M[i, 3]:.6f}]")
    print("\n")
    
    # Compute reprojection error
    avg_error = compute_reprojection_error(pts2d, pts3d, M)
    print(f"Average Reprojection Error: {avg_error:.6f} pixels")
    
    # Show some example projections
    print("\nExample projections (first 5 points):")
    print("Index | 2D Actual      | 2D Projected    | Error")
    print("-" * 50)
    for i in range(min(5, len(pts2d))):
        X_homo = np.array([pts3d[i, 0], pts3d[i, 1], pts3d[i, 2], 1.0])
        p_proj_homo = M @ X_homo
        p_proj = p_proj_homo[:2] / p_proj_homo[2]
        error = np.sqrt((p_proj[0] - pts2d[i, 0])**2 + (p_proj[1] - pts2d[i, 1])**2)
        print(f"{i:5d} | [{pts2d[i, 0]:6.2f}, {pts2d[i, 1]:6.2f}] | [{p_proj[0]:6.2f}, {p_proj[1]:6.2f}] | {error:.4f}")