#!/usr/bin/env python3
"""
Roll Number:bsai23048
Name: noorulhudda  
"""

import argparse
import os
import sys
import numpy as np


def load_task1_data(data_path):
    """
    Load task1 data from text files
    """
    pts2d = np.loadtxt(os.path.join(data_path, "pts2d.txt"))
    pts3d = np.loadtxt(os.path.join(data_path, "pts3d.txt"))
    return pts2d, pts3d


def find_projection(pts2d, pts3d):
    """
    Computes camera projection matrix M using linear least squares
    """
    N = pts2d.shape[0]
    A = np.zeros((2*N, 12))
    
    for i in range(N):
        X, Y, Z = pts3d[i]
        u, v = pts2d[i]
        
        # First equation
        A[2*i, 0] = X
        A[2*i, 1] = Y
        A[2*i, 2] = Z
        A[2*i, 3] = 1
        A[2*i, 8] = -u * X
        A[2*i, 9] = -u * Y
        A[2*i, 10] = -u * Z
        A[2*i, 11] = -u
        
        # Second equation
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
    """
    Compute average reprojection error
    """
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


def main():
    parser = argparse.ArgumentParser(description='Camera Calibration - Task 1: Projection Matrix Estimation')
    parser.add_argument('--input_folder', type=str, required=True,
                       help='Path to input folder containing data')
    parser.add_argument('--output_folder', type=str, required=True,
                       help='Path to output folder for saving results')
    
    args = parser.parse_args()
    
    # Create output folder if it doesn't exist
    if not os.path.exists(args.output_folder):
        os.makedirs(args.output_folder)
    
    print("Task 1: Estimating Projection Matrix M")
    print("=" * 50)
    
    try:
        # Load task1 data
        task1_data_path = os.path.join(args.input_folder, "task1")
        pts2d, pts3d = load_task1_data(task1_data_path)
        
        print(f"Loaded {len(pts2d)} point correspondences")
        
        # Estimate projection matrix
        M = find_projection(pts2d, pts3d)
        
        # Compute reprojection error
        avg_error = compute_reprojection_error(pts2d, pts3d, M)
        
        # Save results
        results_file = os.path.join(args.output_folder, "task1_results.txt")
        with open(results_file, 'w') as f:
            f.write("Task 1: Projection Matrix Estimation Results\n")
            f.write("=" * 50 + "\n\n")
            f.write("Estimated Projection Matrix M (3x4):\n")
            for i in range(3):
                f.write(f"[{M[i, 0]:12.6f}, {M[i, 1]:12.6f}, {M[i, 2]:12.6f}, {M[i, 3]:12.6f}]\n")
            f.write(f"\nAverage Reprojection Error: {avg_error:.6f} pixels\n")
            f.write(f"Number of point correspondences: {len(pts2d)}\n")
        
        print(f"Projection Matrix M estimated successfully!")
        print(f"Average Reprojection Error: {avg_error:.6f} pixels")
        print(f"Results saved to: {results_file}")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    main()#!/usr/bin/env python3
"""
Roll Number: YOUR_ROLL_NUMBER
Name: YOUR_NAME  
Assignment Number: 05
"""

import argparse
import os
import sys
import numpy as np


def load_task1_data(data_path):
    """
    Load task1 data from text files
    """
    pts2d = np.loadtxt(os.path.join(data_path, "pts2d.txt"))
    pts3d = np.loadtxt(os.path.join(data_path, "pts3d.txt"))
    return pts2d, pts3d


def find_projection(pts2d, pts3d):
    """
    Computes camera projection matrix M using linear least squares
    """
    N = pts2d.shape[0]
    A = np.zeros((2*N, 12))
    
    for i in range(N):
        X, Y, Z = pts3d[i]
        u, v = pts2d[i]
        
        # First equation
        A[2*i, 0] = X
        A[2*i, 1] = Y
        A[2*i, 2] = Z
        A[2*i, 3] = 1
        A[2*i, 8] = -u * X
        A[2*i, 9] = -u * Y
        A[2*i, 10] = -u * Z
        A[2*i, 11] = -u
        
        # Second equation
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
    """
    Compute average reprojection error
    """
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


def main():
    parser = argparse.ArgumentParser(description='Camera Calibration - Task 1: Projection Matrix Estimation')
    parser.add_argument('--input_folder', type=str, required=True,
                       help='Path to input folder containing data')
    parser.add_argument('--output_folder', type=str, required=True,
                       help='Path to output folder for saving results')
    
    args = parser.parse_args()
    
    # Create output folder if it doesn't exist
    if not os.path.exists(args.output_folder):
        os.makedirs(args.output_folder)
    
    print("Task 1: Estimating Projection Matrix M")
    print("=" * 50)
    
    try:
        # Load task1 data
        task1_data_path = os.path.join(args.input_folder, "task1")
        pts2d, pts3d = load_task1_data(task1_data_path)
        
        print(f"Loaded {len(pts2d)} point correspondences")
        
        # Estimate projection matrix
        M = find_projection(pts2d, pts3d)
        
        # Compute reprojection error
        avg_error = compute_reprojection_error(pts2d, pts3d, M)
        
        # Save results
        results_file = os.path.join(args.output_folder, "task1_results.txt")
        with open(results_file, 'w') as f:
            f.write("Task 1: Projection Matrix Estimation Results\n")
            f.write("=" * 50 + "\n\n")
            f.write("Estimated Projection Matrix M (3x4):\n")
            for i in range(3):
                f.write(f"[{M[i, 0]:12.6f}, {M[i, 1]:12.6f}, {M[i, 2]:12.6f}, {M[i, 3]:12.6f}]\n")
            f.write(f"\nAverage Reprojection Error: {avg_error:.6f} pixels\n")
            f.write(f"Number of point correspondences: {len(pts2d)}\n")
        
        print(f"Projection Matrix M estimated successfully!")
        print(f"Average Reprojection Error: {avg_error:.6f} pixels")
        print(f"Results saved to: {results_file}")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    main()