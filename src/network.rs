use std::fs::File;
use std::io::{self, BufReader, BufWriter};
use std::iter::zip;
use std::path::PathBuf;

use itertools::{izip, multiunzip};
use na::{DMatrix, DVector};
use rand::rngs::ThreadRng;
use rand_distr::Normal;
use serde::{Deserialize, Serialize};

use crate::activation::ActivationFn;
use crate::cost::CostFn;
use crate::data::Data;

pub struct NetworkBuilder {
    learning_rate: Option<f64>,
    cost_fn: Option<CostFn>,
    layers: Vec<(DVector<f64>, DMatrix<f64>, ActivationFn)>,
    input_size: Option<usize>,
    rand_utils: (ThreadRng, Normal<f64>),
}

impl Default for NetworkBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl NetworkBuilder {
    pub fn new() -> Self {
        let rng = rand::rng();
        let distr = Normal::new(0f64, 1f64).unwrap();

        NetworkBuilder {
            learning_rate: None,
            cost_fn: None,
            layers: vec![],
            input_size: None,
            rand_utils: (rng, distr),
        }
    }

    pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate.replace(learning_rate);
        self
    }

    pub fn with_cost_fn(mut self, cost: CostFn) -> Self {
        self.cost_fn.replace(cost);
        self
    }

    pub fn with_input_size(mut self, size: usize) -> Self {
        self.input_size.replace(size);
        self
    }

    pub fn add_layer_rand(mut self, size: usize, activation_fn: ActivationFn) -> Self {
        let (ref mut rng, distr) = self.rand_utils;
        let prev_size = self
            .layers
            .last()
            .map(|(biases, _, _)| biases.len())
            .or(self.input_size)
            .expect("Provide input size before adding layers");

        let biases = DVector::from_distribution(size, &distr, rng);
        let weights = DMatrix::from_distribution(size, prev_size, &distr, rng);

        self.layers.push((biases, weights, activation_fn));
        self
    }

    #[cfg(test)]
    pub fn add_layer(
        mut self,
        biases: DVector<f64>,
        weights: DMatrix<f64>,
        activation_fn: ActivationFn,
    ) -> Self {
        self.layers.push((biases, weights, activation_fn));
        self
    }

    pub fn build(self) -> Network {
        let (biases, weights, activation_fns): (Vec<_>, Vec<_>, Vec<_>) = multiunzip(self.layers);

        Network {
            learning_rate: self.learning_rate.unwrap(),
            cost_fn: self.cost_fn.unwrap(),
            biases,
            weights,
            activation_fns,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub struct Network {
    learning_rate: f64,
    cost_fn: CostFn,
    activation_fns: Vec<ActivationFn>,
    biases: Vec<DVector<f64>>,
    weights: Vec<DMatrix<f64>>,
}

impl Network {
    pub fn load(path: PathBuf) -> Result<Self, io::Error> {
        let file = File::open(path)?;
        let buf_reader = BufReader::new(file);

        // lol there has to be a better way to do this
        let this = serde_json::from_reader(buf_reader)?;
        Ok(this)
    }

    pub fn save(&self, path: PathBuf) -> Result<(), io::Error> {
        let file = File::create(path)?;
        let mut buf_writer = BufWriter::new(file);
        serde_json::to_writer(&mut buf_writer, &self)?;
        Ok(())
    }

    pub fn train_batch(&mut self, batch: Vec<Data>) {
        if batch.is_empty() {
            return;
        }

        let batch_weight = self.learning_rate / batch.len() as f64;

        let mut nabla_b: Vec<DVector<f64>> = self
            .biases
            .iter()
            .map(|b| DVector::zeros(b.len()))
            .collect();

        let mut nabla_w: Vec<DMatrix<f64>> = self
            .weights
            .iter()
            .map(|w| DMatrix::zeros(w.nrows(), w.ncols()))
            .collect();

        for training_data in batch {
            let (activations, weighted_inputs) = self.feedforward(training_data.input());
            let (bias_diffs, weight_diffs) =
                self.backpropogate(activations, weighted_inputs, training_data.output());

            for (nb, dnb) in zip(nabla_b.iter_mut(), bias_diffs.into_iter()) {
                *nb += dnb;
            }

            for (nw, dnw) in zip(nabla_w.iter_mut(), weight_diffs.into_iter()) {
                *nw += dnw;
            }
        }

        for (bias, bias_diff) in zip(self.biases.iter_mut(), nabla_b.into_iter()) {
            *bias -= batch_weight * bias_diff;
        }

        for (weight, weight_diff) in zip(self.weights.iter_mut(), nabla_w.into_iter()) {
            *weight -= batch_weight * weight_diff;
        }
    }

    pub fn evaluate(&self, test_data: &Data) -> (DVector<f64>, f64) {
        let (mut activations, _) = self.feedforward(test_data.input());
        let results = activations.pop().unwrap();
        let cost = self.cost_fn.evaluate(&results, &test_data.output());

        (results, cost)
    }

    pub fn evaluate_batch(&self, test_batch: Vec<Data>) -> (f64, f64) {
        if test_batch.is_empty() {
            return (0f64, 0f64);
        };

        let batch_size = test_batch.len() as f64;

        let mut accuracy = 0f64;
        let mut cost = 0f64;

        for test_data in test_batch {
            let (results, test_cost) = self.evaluate(&test_data);
            cost += test_cost;

            if results.argmax().0 == test_data.output().argmax().0 {
                accuracy += 1f64;
            }
        }

        (accuracy / batch_size, cost / batch_size)
    }

    fn feedforward(&self, input: DVector<f64>) -> (Vec<DVector<f64>>, Vec<DVector<f64>>) {
        let mut activations = vec![input];
        let mut weighted_inputs = vec![];

        for (biases, weights, activation_fn) in
            izip!(&self.biases, &self.weights, &self.activation_fns)
        {
            let activation = activations.last().unwrap();
            let weighted_input = weights * activation + biases;
            let new_activation = activation_fn.evaluate(&weighted_input);

            weighted_inputs.push(weighted_input);
            activations.push(new_activation);
        }

        (activations, weighted_inputs)
    }

    fn backpropogate(
        &self,
        activations: Vec<DVector<f64>>,
        weighted_inputs: Vec<DVector<f64>>,
        output: DVector<f64>,
    ) -> (Vec<DVector<f64>>, Vec<DMatrix<f64>>) {
        let mut activations = activations.iter().rev(); // henceforth known as "as" :3
        let mut weighted_inputs = weighted_inputs.iter().rev(); // heceforth known as "zs" :)
        let mut activation_fns = self.activation_fns.iter().rev(); // henceforthm known as "sigmas" :>

        let output_a = activations.next().unwrap();
        let output_z = weighted_inputs.next().unwrap();
        let output_sigma = activation_fns.next().unwrap();

        let mut bias_diffs = vec![];
        let mut weight_diffs = vec![];

        // handle output layer
        let delta_b = self
            .cost_fn
            .evaluate_derivative(output_a, &output)
            .component_mul(&output_sigma.evaluate_derivative(output_z));
        let delta_w = &delta_b * &activations.next().unwrap().transpose();

        bias_diffs.push(delta_b);
        weight_diffs.push(delta_w);

        // handle the rest of the layers
        for (a, z, sigma, w) in izip!(
            activations,
            weighted_inputs,
            activation_fns,
            self.weights.iter().rev()
        ) {
            let delta_b = (w.transpose() * bias_diffs.last().unwrap())
                .component_mul(&sigma.evaluate_derivative(z));
            let delta_w = &delta_b * a.transpose();

            bias_diffs.push(delta_b);
            weight_diffs.push(delta_w);
        }

        bias_diffs.reverse();
        weight_diffs.reverse();

        (bias_diffs, weight_diffs)
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_feed_forward() {
        let nw = NetworkBuilder::new()
            .with_input_size(1)
            .add_layer(
                DVector::from_element(1, 1f64),
                DMatrix::from_element(1, 1, 1f64),
                ActivationFn::Sigmoid,
            )
            .with_cost_fn(CostFn::Quadratic)
            .with_learning_rate(1f64)
            .build();

        let input = DVector::from_element(1, 1f64);
        let expected = ActivationFn::Sigmoid.evaluate(&DVector::from_element(1, 2f64));
        let (actual, cost) = nw.evaluate(&Data::from((input, expected.clone())));

        assert_eq!(cost, 0f64);
        assert_eq!(expected, actual);
    }

    #[test]
    fn test_backpropogate() {
        let mut nw = NetworkBuilder::new()
            .with_input_size(1)
            .add_layer(
                DVector::from_element(1, 1f64),
                DMatrix::from_element(1, 1, 1f64),
                ActivationFn::Sigmoid,
            )
            .with_cost_fn(CostFn::Quadratic)
            .with_learning_rate(1f64)
            .build();

        let training_data = Data::from((
            DVector::from_element(1, 1f64),
            DVector::from_element(1, 1f64),
        ));

        nw.train_batch(vec![training_data]);

        let delta = (ActivationFn::Sigmoid
            .evaluate(&DVector::from_element(1, 2f64))
            .add_scalar(-1f64))
            * ActivationFn::Sigmoid.evaluate_derivative(&DVector::from_element(1, 2f64));
        let expected = ActivationFn::Sigmoid.evaluate(&(-2f64 * delta).add_scalar(2f64));

        let test_data = Data::from((DVector::from_element(1, 1f64), expected.clone()));

        let (actual, cost) = nw.evaluate(&test_data);

        assert_eq!(cost, 0f64);
        assert_eq!(expected, actual)
    }
}
