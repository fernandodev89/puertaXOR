#include <iostream>
#include <cmath>
#include <cstdlib>
#include <ctime>

using namespace std;

double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

double dsigmoid(double y) {
    return y * (1.0 - y);
}

int main() {
    srand(time(NULL));

    double X[4][2] = {{0,0},{0,1},{1,0},{1,1}};
    double Y[4] = {0,1,1,0};

    double w_ih[2][2];
    double b_h[2];
    double w_ho[2];
    double b_o;

    for(int i=0;i<2;i++){
        for(int j=0;j<2;j++)
            w_ih[i][j] = ((double)rand()/RAND_MAX)*2-1;
        b_h[i] = ((double)rand()/RAND_MAX)*2-1;
        w_ho[i] = ((double)rand()/RAND_MAX)*2-1;
    }
    b_o = ((double)rand()/RAND_MAX)*2-1;

    double lr = 0.5;

    for(int epoch=0; epoch<10000; epoch++){
        for(int i=0;i<4;i++){
            double h[2];
            for(int j=0;j<2;j++){
                h[j] = sigmoid(X[i][0]*w_ih[0][j] + X[i][1]*w_ih[1][j] + b_h[j]);
            }

            double out = sigmoid(h[0]*w_ho[0] + h[1]*w_ho[1] + b_o);

            double error = Y[i] - out;

            double grad_o = error * dsigmoid(out);

            for(int j=0;j<2;j++){
                w_ho[j] += lr * grad_o * h[j];
            }
            b_o += lr * grad_o;

            double grad_h[2];
            for(int j=0;j<2;j++){
                grad_h[j] = grad_o * w_ho[j] * dsigmoid(h[j]);
            }

            for(int j=0;j<2;j++){
                w_ih[0][j] += lr * grad_h[j] * X[i][0];
                w_ih[1][j] += lr * grad_h[j] * X[i][1];
                b_h[j] += lr * grad_h[j];
            }
        }
    }

    for(int i=0;i<4;i++){
        double h[2];
        for(int j=0;j<2;j++){
            h[j] = sigmoid(X[i][0]*w_ih[0][j] + X[i][1]*w_ih[1][j] + b_h[j]);
        }

        double out = sigmoid(h[0]*w_ho[0] + h[1]*w_ho[1] + b_o);

        cout << X[i][0] << " XOR " << X[i][1] << " = " << round(out) << endl;
    }

    return 0;
}