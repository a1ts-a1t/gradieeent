use na::DVector;

#[derive(Debug, Clone)]
pub struct Data {
    input: DVector<f64>,
    output: DVector<f64>,
}

impl Data {
    pub fn input(&self) -> DVector<f64> {
        self.input.clone()
    }

    pub fn output(&self) -> DVector<f64> {
        self.output.clone()
    }
}

impl From<(DVector<f64>, DVector<f64>)> for Data {
    fn from((input, output): (DVector<f64>, DVector<f64>)) -> Self {
        Data { input, output }
    }
}
