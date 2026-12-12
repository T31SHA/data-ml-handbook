"""Calculate convolution output size and receptive field without a DL runtime."""


def output_size(size, kernel, stride=1, padding=0, dilation=1):
    return (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


layers = [(3, 1, 1), (3, 2, 1), (3, 1, 1)]  # kernel, stride, padding
size = 32
field, jump = 1, 1
print(f"input: {size}x{size}, receptive field: {field}, jump: {jump}")
for index, (kernel, stride, padding) in enumerate(layers, start=1):
    size = output_size(size, kernel, stride, padding)
    field += (kernel - 1) * jump
    jump *= stride
    print(f"layer {index}: map={size}x{size}, receptive field={field}, jump={jump}")
