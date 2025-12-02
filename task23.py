import numpy as np
import os


def homogenize(pts):
    if len(pts.shape) == 1:
        return np.append(pts, 1.0)
    else:
        ones = np.ones((pts.shape[0], 1))
        return np.hstack([pts, ones])


def dehomogenize(pts):
    if len(pts.shape) == 1:
        return pts[:-1] / pts[-1]
    else:
        return pts[:, :-1] / pts[:, -1:]


def normalize_points(pts, shape):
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
    U, S, Vt = np.linalg.svd(F)
    e1 = Vt[-1]
    e1 = e1 / e1[2]
    
    U, S, Vt = np.linalg.svd(F.T)
    e2 = Vt[-1]
    e2 = e2 / e2[2]
    
    return e1, e2


def draw_epipolar_lines(img, pts, F, epipole, is_left=True):
    img_copy = img.copy()
    h, w = img.shape[:2]
    pts_homo = homogenize(pts)
    
    for i, pt in enumerate(pts_homo):
        if is_left:
            line = F.T @ pt
        else:
            line = F @ pt
        
        if abs(line[1]) > 1e-6:
            x0, y0 = 0, int(-line[2] / line[1])
            x1, y1 = w, int(-(line[2] + line[0] * w) / line[1])
        else:
            x0, y0 = int(-line[2] / line[0]), 0
            x1, y1 = int(-line[2] / line[0]), h
        
        cv2.line(img_copy, (x0, y0), (x1, y1), (0, 255, 0), 1)
        cv2.circle(img_copy, (int(pts[i, 0]), int(pts[i, 1])), 3, (0, 0, 255), -1)
    
    if abs(epipole[2]) > 1e-6:
        epipole_cart = epipole[:2] / epipole[2]
        if 0 <= epipole_cart[0] < w and 0 <= epipole_cart[1] < h:
            cv2.circle(img_copy, (int(epipole_cart[0]), int(epipole_cart[1])), 5, (255, 0, 0), -1)
    
    return img_copy


def find_triangulation(K1, K2, F, pts1, pts2):
    E = K2.T @ F @ K1
    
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
        
        pts1_homo = homogenize(pts1)
        pts2_homo = homogenize(pts2)
        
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
    try:
        import matplotlib.pyplot as plt
        points_3d = dehomogenize(pcd)
        
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2], s=1, alpha=0.6)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
    except ImportError:
        print("Matplotlib not available for visualization")


if __name__ == '__main__':
    names = os.listdir("data/task23")
    output = "results/"
    
    if not os.path.exists(output):
        os.makedirs(output)
    
    for name in names:
        print(f"Processing: {name}")
        
        try:
            import cv2
            img1 = cv2.imread(os.path.join("data/task23", name, "im1.png"))
            img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
            img2 = cv2.imread(os.path.join("data/task23", name, "im2.png"))
            img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
            data = np.load(os.path.join("data/task23", name, "data.npz"))
            pts1 = data['pts1'].astype(float)
            pts2 = data['pts2'].astype(float)
            K1 = data['K1']
            K2 = data['K2']
            shape = img1_gray.shape
            
            F = find_fundamental_matrix(shape, pts1, pts2)
            
            if abs(F[2, 2]) > 1e-10:
                F_normalized = F / F[2, 2]
            else:
                F_normalized = F
                
            print(f"F for {name}:")
            print(F_normalized)
            
            F_cv, _ = cv2.findFundamentalMat(pts1, pts2, cv2.FM_8POINT)
            if F_cv is not None and abs(F_cv[2, 2]) > 1e-10:
                F_cv_normalized = F_cv / F_cv[2, 2]
                print(f"OpenCV F for {name}:")
                print(F_cv_normalized)
            
            e1, e2 = compute_epipoles(F)
            print(f"e1: {e1}")
            print(f"e2: {e2}")
            
            img1_epipolar = draw_epipolar_lines(img1, pts1, F, e2, is_left=True)
            img2_epipolar = draw_epipolar_lines(img2, pts2, F, e1, is_left=False)
            
            cv2.imwrite(os.path.join(output, f"{name}_epipolar1.png"), img1_epipolar)
            cv2.imwrite(os.path.join(output, f"{name}_epipolar2.png"), img2_epipolar)
            
            if name in ['reallyInwards', 'xtrans']:
                with open(os.path.join(output, f"{name}_epipoles.txt"), 'w') as f:
                    f.write(f"e1: {e1}\n")
                    f.write(f"e2: {e2}\n")
            
            if name == 'reallyInwards':
                E = K2.T @ F @ K1
                print(f"E for reallyInwards:")
                print(E)
                
                pcd = find_triangulation(K1, K2, F, pts1, pts2)
                if pcd is not None:
                    save_point_cloud(pcd, os.path.join(output, f"{name}_pointcloud.png"))
                    np.save(os.path.join(output, f"{name}_pointcloud.npy"), pcd)
            
            print("-" * 50)
            
        except Exception as e:
            print(f"Error processing {name}: {e}")