import numpy as np

print("=" * 50)
print("DEEP LEARNING LAB")
print("Experiment 1: Convolution and Max-Pooling")
print("=" * 50)


input_matrix = np.array([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16]
])


kernel = np.array([
    [1, 0],
    [0, 1]
])

print("\n1. Original Input Matrix:")
print(input_matrix)

print("\n2. Kernel:")
print(kernel)



def convolution(matrix, kernel, stride=1, padding=0):
    if padding > 0:
        matrix = np.pad(
            matrix,
            ((padding, padding), (padding, padding)),
            mode="constant"
        )

    kernel_height, kernel_width = kernel.shape
    input_height, input_width = matrix.shape

    output_height = (
        (input_height - kernel_height) // stride
    ) + 1

    output_width = (
        (input_width - kernel_width) // stride
    ) + 1

    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):
            region = matrix[
                i * stride:i * stride + kernel_height,
                j * stride:j * stride + kernel_width
            ]

            output[i, j] = np.sum(region * kernel)

    return output



def max_pooling(matrix, pool_size=2, stride=2):
    input_height, input_width = matrix.shape

    output_height = (
        (input_height - pool_size) // stride
    ) + 1

    output_width = (
        (input_width - pool_size) // stride
    ) + 1

    output = np.zeros((output_height, output_width))

    for i in range(output_height):
        for j in range(output_width):
            region = matrix[
                i * stride:i * stride + pool_size,
                j * stride:j * stride + pool_size
            ]

            output[i, j] = np.max(region)

    return output



conv_result = convolution(input_matrix, kernel)

print("\n3. Convolution Result:")
print(conv_result)


pool_result = max_pooling(input_matrix)

print("\n4. Max-Pooling Result:")
print(pool_result)

print("\nExperiment 1 completed successfully!")

# EXPERIMENT 2: KERNEL SIZE, STRIDE AND PADDING


import matplotlib.pyplot as plt

print("\n" + "=" * 50)
print("EXPERIMENT 2: KERNEL SIZE, STRIDE AND PADDING")
print("=" * 50)


sample_matrix = np.arange(1, 65).reshape(8, 8)

print("\nOriginal 8x8 matrix:")
print(sample_matrix)


experiments = [
    (3, 1, 0),
    (3, 1, 1),
    (3, 2, 0),
    (3, 2, 1),
    (5, 1, 0),
    (5, 1, 1)
]

results = []

for kernel_size, stride, padding in experiments:
    test_kernel = np.ones((kernel_size, kernel_size))

    result = convolution(
        sample_matrix,
        test_kernel,
        stride=stride,
        padding=padding
    )

    results.append(
        (kernel_size, stride, padding, result.shape)
    )

    print(
        f"Kernel: {kernel_size}x{kernel_size}, "
        f"Stride: {stride}, Padding: {padding}, "
        f"Output dimensions: {result.shape}"
    )


labels = [
    f"K={k}, S={s}, P={p}"
    for k, s, p, shape in results
]

heights = [shape[0] for k, s, p, shape in results]
widths = [shape[1] for k, s, p, shape in results]

x = np.arange(len(labels))
bar_width = 0.35

plt.figure(figsize=(11, 5))

plt.bar(x - bar_width / 2, heights, bar_width, label="Output height")
plt.bar(x + bar_width / 2, widths, bar_width, label="Output width")

plt.xticks(x, labels, rotation=25)
plt.ylabel("Number of pixels")
plt.title("Effect of Kernel Size, Stride and Padding")
plt.legend()
plt.tight_layout()

import os
os.makedirs("outputs", exist_ok=True)

plt.savefig("outputs/kernel_comparison.png", dpi=150)
plt.show()

print("\nGraph saved to outputs/kernel_comparison.png")
print("Experiment 2 completed successfully!")