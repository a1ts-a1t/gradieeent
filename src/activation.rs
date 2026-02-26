use na::DVector;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub enum ActivationFn {
    Relu,
    Sigmoid,
    Softmax,
}

impl ActivationFn {
    pub fn evaluate(&self, inputs: &DVector<f64>) -> DVector<f64> {
        match self {
            ActivationFn::Relu => inputs.map(|x| if x < 0f64 { 0f64 } else { x }),
            ActivationFn::Sigmoid => inputs.map(|x| 1f64 / (1f64 + (-x).exp())),
            ActivationFn::Softmax => {
                let exps = inputs.map(|x| x.exp());
                let exp_sum = exps.sum();
                (1f64 / exp_sum) * exps
            }
        }
    }

    pub fn evaluate_derivative(&self, inputs: &DVector<f64>) -> DVector<f64> {
        match self {
            ActivationFn::Relu => inputs.map(|x| if x < 0f64 { 0f64 } else { 1f64 }),
            ActivationFn::Sigmoid => {
                let eval = self.evaluate(inputs);
                eval.component_mul(&(-&eval).add_scalar(1f64))
            }
            ActivationFn::Softmax => {
                let eval = self.evaluate(inputs);
                let outer_product = &eval * &eval.transpose();
                let interm = &outer_product * DVector::repeat(outer_product.nrows(), 1f64);
                eval - interm
            }
        }
    }
}

#[cfg(test)]
mod test {
    use std::f64::consts::E;

    use super::*;

    #[test]
    fn test_sigmoid() {
        let activation_fn = ActivationFn::Sigmoid;
        let input = DVector::repeat(3, 1f64);

        let expected = DVector::repeat(3, E / (1f64 + E));
        let actual = activation_fn.evaluate(&input);

        assert_eq!(expected, actual);

        let expected = DVector::repeat(3, E / (1f64 + E).powi(2));
        let actual = activation_fn.evaluate_derivative(&input);

        assert_eq!(expected, actual);
    }
}
