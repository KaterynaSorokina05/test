def copy_matrix(M):
    return [[M[i][j] for j in range(len(M[0]))] for i in range(len(M))]

# ==========================================

def multiply_matrices(A, B):
    n = len(A)
    m = len(B[0])
    p = len(B)
    C = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            for k in range(p):
                C[i][j] += A[i][k] * B[k][j]
    return C

# ==========================================

def gauss_solver(A, B):
    """
Basic Gaussian algorithm.
A - coefficient matrix (n x n)
B - free term matrix (n x m). For SLAR m=1, for inverse m=n.
""" 
    n = len(A)
    m = len(B[0])
    eps = 1e-10  # Accuracy to check for degeneracy
    det = 1.0
    swaps = 0
    
    # Create an augmented matrix [A | B]
    aug = []
    for i in range(n):
        row = [A[i][j] for j in range(n)] + [B[i][j] for j in range(m)]
        aug.append(row)
        
    # 1. STRAIGHT WAY
    for k in range(n):
        # Search for the main element by column
        max_val = abs(aug[k][k])
        max_row = k
        for i in range(k + 1, n):
            if abs(aug[i][k]) > max_val:
                max_val = abs(aug[i][k])
                max_row = i
                
        # Degeneracy check
        if max_val < eps:
            raise ValueError("Stopping: Matrix is singular or close to singular (determinant ~ 0).")
            
        # Rearrange rows if necessary
        if max_row != k:
            aug[k], aug[max_row] = aug[max_row], aug[k]
            swaps += 1
            
        # Zeroing elements under the main
        for i in range(k + 1, n):
            factor = aug[i][k] / aug[k][k]
            for j in range(k, n + m):
                aug[i][j] -= factor * aug[k][j]
                
    # 2. CALCULATION OF THE DETERMINANT
    for i in range(n):
        det *= aug[i][i]
    if swaps % 2 != 0:
        det = -det
        
    # Extract the echelon (upper triangular) matrix A
    upper_A = [[aug[i][j] for j in range(n)] for i in range(n)]
    
   # 3. REVERSE
    X = [[0.0] * m for _ in range(n)]
    for col in range(m):  # Solve for each column B
        for i in range(n - 1, -1, -1):
            s = sum(aug[i][j] * X[j][col] for j in range(i + 1, n))
            X[i][col] = (aug[i][n + col] - s) / aug[i][i]
            
    return X, det, upper_A

# ==========================================

def print_matrix(M, name=""):
    if name: print(f"--- {name} ---")
    for row in M:
        print(" ".join(f"{val:8.4f}" for val in row))
    print()

# ==========================================
# Main program
# ==========================================
# 1. Read the dimension
print("=== Program: Gaussian method with principal element selection ===\n")
n = int(input("Enter the matrix dimension (n): "))
# 2. Read the matrix A
print(f"\n--- Input of the coefficient matrix A ({n}x{n}) ---")
print("Enter the elements of each row separated by spaces.")
A = []
for i in range(n):
    row = list(map(float, input(f"Row {i+1}: ").split()))
    A.append(row)

# 3. Read vector B
print(f"\n--- Input of the vector of free terms B ({n}x1) ---")
B_slae = []
for i in range(n):
    val = float(input(f"Element b[{i+1}]: "))
    B_slae.append([val])  # Wrap it in a list so it's a column

print("\nInitial matrix A:")
print_matrix(A)

try:
    # TASK 1: SLAR and Determinant
    print("\n=== 1. SOLUTION OF THE SYSTEM OF LINEAR EQUATIONS ===")
    X_slae, det_A, upper_A = gauss_solver(A, B_slae)

    print(f"Determinant of matrix A: {det_A:.6f}\n")    
    print_matrix(upper_A, "Simplified matrix A")
    print_matrix(X_slae, "Solution of the system (vector X)")

    # TASK 1: Verification of the solution
    check_B = multiply_matrices(A, X_slae)
    print_matrix(check_B, "Verification of the system (A * X). Should match the initial B")



except ValueError as e:
    print(f"\nError: {e}")