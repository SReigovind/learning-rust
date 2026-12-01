// We use the Tensor data structure from the tensor.rs using crate.
use crate::tensor::Tensor;

// Convolution Forward Pass
//
// This function performs 2D convolution operation using a single channel
// and a single convolutional kernel.
//
// For this exercise we use:
// - Stride = 1.
// - Padding = 0.
// - No bias.
// Hence:
// Input shape: [H, W].
// Kernel shape: [K_h, K_w].
// Output shape: [H - K_h + 1, W - K_w + 1].
pub fn conv2d(input: &Tensor, kernel: &Tensor) -> Tensor{
	// We need to verify that both input and kernel are 2D tensors.
	assert_eq!(input.shape.len(), 2);
	assert_eq!(kernel.shape.len(), 2);

	// Extract input height and width.
	let input_h = input.shape[0];
	let input_w = input.shape[1];

	// Extract kernel height and width.
	let kernel_h = kernel.shape[0];
	let kernel_w = kernel.shape[1];

	// We need to verify that the kernel fits inside the input.
	assert!(kernel_h <= input_h && kernel_w <= input_w);

	// Calculating the output dimensions with no padding and 1 stride.
	let output_h = input_h - kernel_h + 1;
	let output_w = input_w - kernel_w + 1;

	// Create a zero filled tensor for the output tensor.
	let mut output = Tensor::new(
		vec![0.0; output_h * output_w],
		vec![output_h, output_w],
	);

	// Now we start to iterate over every possible kernel positions.
	for i in 0..output_h{
		for j in 0..output_w{
			// We define an accumulator for the dot product sum
			let mut sum = 0.0;

			// Now we iterate over every row and col of the kernel.
			for u in 0..kernel_h{
				for v in 0..kernel_w{
					// We take the corresponding input element.
					let input_val = input.get(&[i+u, j+v]);
					// We take the corresponding kernel weight.
					let kernal_weight = kernel.get(&[u, v]);
					// Calculate the dot product and sum it up.
					sum += input_val * kernal_weight;
				}
			}
			// We store the completed dot product in the output feature map.
			output.set(&[i, j], sum);
		}
	}
	// Returning the completed conv output.
	output
}

// Convolution Backward Pass
//
// Calculate the gradients with respect to the input and kernel.
//
// Inputs:
// - input: The original input tensor.
// - kernel: The original kernel weights.
// - grad_output: The upstream gradient dL/dY.
//
// Returning:
// - grad_input: Gradient dL/dX.
// - grad_kernel: Gradient dL/dW.
pub fn conv2d_backward(input: &Tensor, kernel: &Tensor,
	grad_output: &Tensor,) -> (Tensor, Tensor){
		// Extract input height and width.
		let input_h = input.shape[0];
		let input_w = input.shape[1];
		
		// Extract kernel height and width.
		let kernel_h = kernel.shape[0];
		let kernel_w = kernel.shape[1];

		// Calculate the expected convolution output dimensions.
		let output_h = input_h - kernel_h + 1;
		let output_w = input_w - kernel_w + 1;

		// Ensure the upstream gradient matches the expected shape.
		assert_eq!(
			grad_output.shape, vec![output_h, output_w],
			"Upstread gradient shape must match convolution output shape."
		);

		// Initialize input gradients to 0.
		let mut grad_input = Tensor::new(
			vec![0.0; input_h * input_w],
			vec![input_h, input_w],
		);

		// Initialize kernel gradients to 0.
		let mut grad_kernel = Tensor::new(
			vec![0.0; kernel_h * kernel_w],
			vec![kernel_h, kernel_w]
		);

		// Iterate over every output position.
		for i in 0..output_h{
			for j in 0..output_w{
				// Get the upstread gradient at this position.
				// This is dL/dY[i, j]
				let grad = grad_output.get(&[i, j]);

				// Iterate over the corresponding input patch and kernel.
				for u in 0..kernel_h{
					for v in 0..kernel_w{
						// Get the input value used during the forward pass.
						let input_val = input.get(&[i + u, j + v]);
						// Get the kernel weight used during the forward pass.
						let kernel_weight = kernel.get(&[u, v]);

						// Calculating the gradient wrt input.
						// First get the grad accumulated from previous input.
						let current_input_grad = grad_input.get(&[i + u, j + v]);

						// Applying the chain rule here.
						// dL/dX = dL/dX + (dL/dY) * W.
						grad_input.set(&[i + u, j + v],
						current_input_grad + grad * kernel_weight,
						);

						// Now calculating the gradient wrt kernel.
						// Reading the grad accumulated for this kernel weight.
						let current_kernel_grad = grad_kernel.get(&[u, v]);

						// Applying chain rule here.
						// dL/dW = dL/dW + (dL/dY) * X.
						grad_kernel.set(&[u, v],
						current_kernel_grad + grad * input_val);
					}
				}
			}
		}
		// We return both grads.
		(grad_input, grad_kernel)
		
	} 
