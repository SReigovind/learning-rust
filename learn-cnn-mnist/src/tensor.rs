// A public structure to hold our tensor informations.
pub struct Tensor{
	pub data: Vec<f32>, // A vector to hold the values of the tensor.
	pub shape: Vec<usize>, // A vector to hold the shape of the tensor.
}

// Implementations over the Tensor struct.
impl Tensor{
	// Tensor constructor.
	pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Tensor{
		// First we need to ensure that the data length
		// matches the shape of the tensor. So we use assert.
		let num_elements: usize = shape.iter().product();
		
		assert_eq!(
			data.len(), num_elements,
			"Data length must match the tensor shape."
		);
		// If the assertion passes, then we construct
		// the tensor object and return it.
		Tensor{data, shape}
	}
	// The function which is used to acquire the flat index.
	pub fn flat_index(&self, indices: &[usize]) -> usize{
		// We need to once again check that the coordinates
		// passed are appropriate for the tensor dimensions.
		assert_eq!(
			indices.len(), self.shape.len(),
			"Number of indices must match tensor dimensions."
		);
		// flat accumulates the final flat index.
		// stride is used to apply the flattening scaling
		// based on the positioning of the coordinate.
		let mut flat = 0;
		let mut stride = 1;
		// We go in a reverse order for computational simplicity.
		for dim in (0..self.shape.len()).rev(){
			// We need to make sure the given indice is a valid one.
			assert!(
				indices[dim] < self.shape[dim],
				"Tensor index out of bounds."
			);
			// The coordinate's contribution to the flat indexing.
			flat += indices[dim] * stride;
			// Updating the scaling value for the next dimension.
			stride *= self.shape[dim];
		}
		// We then return the finally calculated flat index.
		flat
	}

	// The funtion used to read the value at a given coordinate.
	pub fn get(&self, indices: &[usize]) -> f32{
		// Convert the coordinate into flat index.
		let index = self.flat_index(indices);
		// Read the value at the index and return it.
		self.data[index]
	}

	// The function used to set the value at a given coordinate.
	pub fn set(&self, indices: &[usize], value: f32){
		// Convert the coordinate into a flat index.
		let index = self.flat_index(indices);
		// Set the value at the index.
		self.data[index] = value;
	}
}
