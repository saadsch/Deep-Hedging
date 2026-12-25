

# Iterative version
def factorial(n):
    if n < 0:
        raise ValueError("n must be non-negative")
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result

# Recursive version
def factorial_rec(n):
    if n < 0:
        raise ValueError("n must be non-negative")
    return 1 if n <= 1 else n * factorial_rec(n - 1)

print(factorial(5))      # 120
print(factorial_rec(5))  # 120
