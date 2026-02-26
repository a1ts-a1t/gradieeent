use std::iter::zip;

use na::DVector;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub enum CostFn {
    Quadratic,
    CrossEntropy,
}

impl CostFn {
    /**
     * This is the evaluated cost fn for a single training example,
     * not the one averaged over an entire batch
     */
    pub fn evaluate(&self, inputs: &DVector<f64>, outputs: &DVector<f64>) -> f64 {
        match self {
            CostFn::Quadratic => 0.5 * (inputs - outputs).norm_squared(),
            CostFn::CrossEntropy => {
                let mut sum = 0f64;

                // idk this gives better vibes to me than the more functional zip_map + sum
                for (input, output) in zip(inputs.iter(), outputs.iter()) {
                    sum -= output * input.ln() + (1f64 - output) * (1f64 - input).ln();
                }

                sum
            }
        }
    }

    pub fn evaluate_derivative(
        &self,
        inputs: &DVector<f64>,
        outputs: &DVector<f64>,
    ) -> DVector<f64> {
        match self {
            CostFn::Quadratic => inputs - outputs,
            CostFn::CrossEntropy => DVector::zip_map(inputs, outputs, |input, output| {
                (1f64 - output) / (1f64 - input) - output / input
            }),
        }
    }
}
