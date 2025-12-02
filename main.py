#!/usr/bin/env python3
"""
Roll Number: bsai23048
Name: noorulhudda
Assignment Number: 05
"""

import argparse
import os
import sys
import numpy as np


def load_points_data(pts2d_path, pts3d_path):
    """Load 2D and 3D points from text files"""
    pts2d = np.loadtxt(pts2d_path)
    pts3d = np.loadtxt(pts3d_path)
    return pts2d, pts3d


def find_projection(pts2d, pts3d):
    """Compute projection matrix M using linear least squares"""
    N = pts2d.shape[0]
    A = np.zeros((2*N, 12))
    
    for i in range(N):
        X, Y, Z = pts3d[i]
        u, v = pts2d[i]
        
        A[2*i, 0] = X
        A[2*i, 1] = Y
        A[2*i, 2] = Z
        A[2*i, 3] = 1
        A[2*i, 8] = -u * X
        A[2*i, 9] = -u * Y
        A[2*i, 10] = -u * Z
        A[2*i, 11] = -u
        
        A[2*i+1, 4] = X
        A[2*i+1, 5] = Y
        A[2*i+1, 6] = Z
        A[2*i+1, 7] = 1
        A[2*i+1, 8] = -v * X
        A[2*i+1, 9] = -v * Y
        A[2*i+1, 10] = -v * Z
        A[2*i+1, 11] = -v
    
    U, S, Vt = np.linalg.svd(A)
    m = Vt[-1, :]
    M = m.reshape(3, 4)
    
    return M


def compute_reprojection_error(pts2d, pts3d, M):
    """Compute average reprojection error"""
    N = pts2d.shape[0]
    total_error = 0.0
    
    for i in range(N):
        X_homo = np.array([pts3d[i, 0], pts3d[i, 1], pts3d[i, 2], 1.0])
        p_proj_homo = M @ X_homo
        
        if abs(p_proj_homo[2]) > 1e-10:
            p_proj = p_proj_homo[:2] / p_proj_homo[2]
        else:
            p_proj = p_proj_homo[:2]
        
        error = np.sqrt((p_proj[0] - pts2d[i, 0])**2 + (p_proj[1] - pts2d[i, 1])**2)
        total_error += error
    
    return total_error / N


def homogenize(pts):
    """Convert 2D points to homogeneous coordinates"""
    if len(pts.shape) == 1:
        return np.append(pts, 1.0)
    else:
        ones = np.ones((pts.shape[0], 1))
        return np.hstack([pts, ones])


def dehomogenize(pts):
    """Convert homogeneous coordinates to Cartesian coordinates"""
    if len(pts.shape) == 1:
        return pts[:-1] / pts[-1]
    else:
        return pts[:, :-1] / pts[:, -1:]


def normalize_points(pts, shape):
    """Normalize points by scaling and centering"""
    h, w = shape
    mean = np.array([w/2, h/2])
    scale = np.array([w, h])
    
    pts_normalized = (pts - mean) / scale
    T = np.array([
        [1/scale[0], 0, -mean[0]/scale[0]],
        [0, 1/scale[1], -mean[1]/scale[1]],
        [0, 0, 1]
    ])
    
    return pts_normalized, T


def find_fundamental_matrix(shape, pts1, pts2):
    """Compute fundamental matrix using eight-point algorithm"""
    N = pts1.shape[0]
    
    pts1_norm, T1 = normalize_points(pts1, shape)
    pts2_norm, T2 = normalize_points(pts2, shape)
    
    pts1_homo = homogenize(pts1_norm)
    pts2_homo = homogenize(pts2_norm)
    
    A = np.zeros((N, 9))
    
    for i in range(N):
        u1, v1, _ = pts1_homo[i]
        u2, v2, _ = pts2_homo[i]
        
        A[i] = [
            u2*u1, u2*v1, u2, 
            v2*u1, v2*v1, v2,
            u1, v1, 1
        ]
    
    U, S, Vt = np.linalg.svd(A)
    F_norm = Vt[-1].reshape(3, 3)
    
    U, S, Vt = np.linalg.svd(F_norm)
    S[2] = 0
    F_norm = U @ np.diag(S) @ Vt
    
    F = T2.T @ F_norm @ T1
    
    if abs(F[2, 2]) > 1e-10:
        F = F / F[2, 2]
    
    return F


def compute_epipoles(F):
    """Compute epipoles from fundamental matrix"""
    U, S, Vt = np.linalg.svd(F)
    e1 = Vt[-1]
    e1 = e1 / e1[2]
    
    U, S, Vt = np.linalg.svd(F.T)
    e2 = Vt[-1]
    e2 = e2 / e2[2]
    
    return e1, e2


def compute_essential_matrix(K1, K2, F):
    """Compute essential matrix from fundamental matrix"""
    E = K2.T @ F @ K1
    return E


def triangulate_points(P1, P2, pts1, pts2):
    """Triangulate 3D points from 2D correspondences"""
    N = pts1.shape[0]
    pcd = np.zeros((N, 4))
    
    for i in range(N):
        A = np.zeros((4, 4))
        
        u1, v1 = pts1[i]
        u2, v2 = pts2[i]
        
        A[0] = u1 * P1[2] - P1[0]
        A[1] = v1 * P1[2] - P1[1]
        A[2] = u2 * P2[2] - P2[0]
        A[3] = v2 * P2[2] - P2[1]
        
        U, S, Vt = np.linalg.svd(A)
        X = Vt[-1]
        pcd[i] = X / X[3]
    
    return pcd


def find_triangulation(K1, K2, F, pts1, pts2):
    """Find 3D points through triangulation"""
    E = compute_essential_matrix(K1, K2, F)
    
    P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    
    try:
        import cv2
        R1, R2, t = cv2.decomposeEssentialMat(E)
        
        possible_P2 = [
            K2 @ np.hstack([R1, t]),
            K2 @ np.hstack([R1, -t]),
            K2 @ np.hstack([R2, t]),
            K2 @ np.hstack([R2, -t])
        ]
        
        max_points_in_front = 0
        best_pcd = None
        
        for P2 in possible_P2:
            pcd_homo = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
            points_cam1 = (P1 @ pcd_homo).T
            points_cam2 = (P2 @ pcd_homo).T
            
            depth_cam1 = points_cam1[:, 2]
            depth_cam2 = points_cam2[:, 2]
            
            points_in_front = np.sum((depth_cam1 > 0) & (depth_cam2 > 0))
            
            if points_in_front > max_points_in_front:
                max_points_in_front = points_in_front
                best_pcd = pcd_homo.T
        
        return best_pcd
    
    except ImportError:
        print("OpenCV not available for triangulation")
        return None


def save_point_cloud(pcd, filename):
    """Save point cloud visualization"""
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        
        points_3d = dehomogenize(pcd)
        
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2], s=1, alpha=0.6)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('3D Point Cloud')
        
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        np.save(filename.replace('.png', '.npy'), pcd)
        
    except ImportError:
        print("Matplotlib not available for visualization")


def run_task1(input_folder, output_folder):
    """Run Task 1: Projection Matrix Estimation"""
    print("\n" + "="*60)
    print("Task 1: Estimating Projection Matrix M")
    print("="*60)
    
    try:
        task1_data_path = os.path.join(input_folder, "task1")
        pts2d, pts3d = load_points_data(
            os.path.join(task1_data_path, "pts2d.txt"),
            os.path.join(task1_data_path, "pts3d.txt")
        )
        
        print(f"Loaded {len(pts2d)} point correspondences")
        
        M = find_projection(pts2d, pts3d)
        avg_error = compute_reprojection_error(pts2d, pts3d, M)
        
        results_file = os.path.join(output_folder, "task1_results.txt")
        with open(results_file, 'w') as f:
            f.write("Task 1: Projection Matrix Estimation Results\n")
            f.write("="*50 + "\n\n")
            f.write("Estimated Projection Matrix M (3x4):\n")
            for i in range(3):
                f.write(f"[{M[i, 0]:12.6f}, {M[i, 1]:12.6f}, {M[i, 2]:12.6f}, {M[i, 3]:12.6f}]\n")
            f.write(f"\nAverage Reprojection Error: {avg_error:.6f} pixels\n")
            f.write(f"Number of point correspondences: {len(pts2d)}\n")
        
        print(f"Projection Matrix M estimated successfully!")
        print(f"Average Reprojection Error: {avg_error:.6f} pixels")
        print(f"Results saved to: {results_file}")
        
        return True
        
    except Exception as e:
        print(f"Error in Task 1: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_task23(input_folder, output_folder):
    """Run Task 2 and 3: Fundamental Matrix and Triangulation"""
    print("\n" + "="*60)
    print("Task 2 & 3: Fundamental Matrix and Triangulation")
    print("="*60)
    
    task23_path = os.path.join(input_folder, "task23")
    if not os.path.exists(task23_path):
        print(f"Task 2&3 data folder not found: {task23_path}")
        return False
    
    names = ['temple', 'ztrans', 'xtrans', 'reallyInwards']
    
    for name in names:
        print(f"\nProcessing: {name}")
        
        try:
            data_path = os.path.join(task23_path, name)
            
            if not os.path.exists(data_path):
                print(f"Dataset {name} not found, skipping...")
                continue
            
            data = np.load(os.path.join(data_path, "data.npz"))
            pts1 = data['pts1'].astype(float)
            pts2 = data['pts2'].astype(float)
            K1 = data['K1']
            K2 = data['K2']
            
            try:
                import cv2
                img1 = cv2.imread(os.path.join(data_path, "im1.png"))
                shape = img1.shape[:2]
            except:
                shape = (480, 640)
            
            F = find_fundamental_matrix(shape, pts1, pts2)
            
            if abs(F[2, 2]) > 1e-10:
                F_normalized = F / F[2, 2]
            else:
                F_normalized = F
            
            print(f"\nFundamental Matrix F for {name}:")
            print(F_normalized)
            
            e1, e2 = compute_epipoles(F)
            print(f"\nEpipole e1: {e1}")
            print(f"Epipole e2: {e2}")
            
            results_file = os.path.join(output_folder, f"{name}_results.txt")
            with open(results_file, 'w') as f:
                f.write(f"Results for dataset: {name}\n")
                f.write("="*40 + "\n\n")
                f.write("Fundamental Matrix F:\n")
                for i in range(3):
                    f.write(f"[{F_normalized[i, 0]:12.6f}, {F_normalized[i, 1]:12.6f}, {F_normalized[i, 2]:12.6f}]\n")
                f.write(f"\nEpipole e1: {e1}\n")
                f.write(f"Epipole e2: {e2}\n")
            
            if name == 'reallyInwards':
                E = compute_essential_matrix(K1, K2, F)
                print(f"\nEssential Matrix E for {name}:")
                print(E)
                
                with open(results_file, 'a') as f:
                    f.write(f"\nEssential Matrix E:\n")
                    for i in range(3):
                        f.write(f"[{E[i, 0]:12.6f}, {E[i, 1]:12.6f}, {E[i, 2]:12.6f}]\n")
                
                pcd = find_triangulation(K1, K2, F, pts1, pts2)
                if pcd is not None:
                    pcd_file = os.path.join(output_folder, f"{name}_pointcloud.png")
                    save_point_cloud(pcd, pcd_file)
                    print(f"Point cloud saved to: {pcd_file}")
            
            print(f"Results saved to: {results_file}")
            
        except Exception as e:
            print(f"Error processing {name}: {e}")
            import traceback
            traceback.print_exc()
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Computer Vision Assignment 05')
    parser.add_argument('--input_folder', type=str, required=True,
                       help='Path to input folder containing data')
    parser.add_argument('--output_folder', type=str, required=True,
                       help='Path to output folder for saving results')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.output_folder):
        os.makedirs(args.output_folder)
    
    print("Starting Computer Vision Assignment 05")
    print("="*60)
    
    # Run Task 1
    task1_success = run_task1(args.input_folder, args.output_folder)
    
    # Run Task 2 & 3
    task23_success = run_task23(args.input_folder, args.output_folder)
    
    print("\n" + "="*60)
    print("Assignment completed!")
    
    if task1_success:
        print(" Task 1 completed successfully")
    else:
        print(" Task 1 encountered errors")
    
    if task23_success:
        print(" Task 2 & 3 completed successfully")
    else:
        print(" Task 2 & 3 encountered errors")
    
    print(f"\nAll results saved to: {args.output_folder}")
    print("="*60)


if __name__ == '__main__':
    main()