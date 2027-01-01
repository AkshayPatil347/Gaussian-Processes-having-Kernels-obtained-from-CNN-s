https://www.researchgate.net/publication/415074502_Gaussian_Processes_for_Different_Architectures_of_Neural_Networks

Four Cases are implemented ->

Case 1 -> Lagrangian Trainable Kernel dependent on the input vector i.e. Forward 1 to 1 activation * Linear dot product or L2 between the x_i and x_j or both for i and j datapoints ...
Epoch [087/500] | Train Loss: 1.3483 | Val Loss: 1.4975 | SVM Acc (Tr/Val): 53.41% / 47.93% --> Forward 1 to 1 Lagrangian Kernel

Case 2 -> (Functional Form of Case 1)
Lagrangian Trainable Kernel dependent on the input vector i.e. torch.sigmoid((W@x_i).(W.T@x_j.T))* Linear dot product or L2 between the x_i and x_j for i and j datapoints ...
one can also do a element wise multilayered chebysev Nonlinearity , on linear transformation on the whole input and then Chebyshev , or FFNN or CNN ...
Epoch [036/500] | Loss: 1.0386 (SVM: 1.0386) | SVM Acc (Tr/Val): 63.79% / 54.25% , Best val -> To be included .... Lagrangian Kernel SVM with Trainable Lagrangian Multiplier
One can do this with Patch Extraction like CNN for further Increasing the accuracy...

Case 3 -> Kernel of CNN (Not a one to one map of the input kernel) and then accuracy on dual , trivial but implemented.
Epoch [036/200] | CLS: 0.7446 | 1-to-1 K (Tr/Te): 0.00833/0.00810 | CNN Acc (Tr/Te): 89.62%/84.53% (Best: 86.07%) | Dual Loss: 0.7862 | Dual Acc (Tr/Te): 88.92% / 84.43% (Best: 87.11%)

Case 4 -> One to One Map from Input Trainable kernel to the CNN kernel -> One should change the Trainable Kernel to some other CNN (which becomes a case of Knowledge Distillation) for exact one to one map
as the spatial symmetry via parameter sharing is not preserved in this trainable kernel hence one to many plot , to get the exact linear line on this plot we can use the same CNN for K_in and K_out
All in all this becomes a part of Knowledge Distillation... One to many case can be modelled as noise in the probability distribution i.e. Gaussian Processes Regression on K_out vs K_in i.e.
via sampling one can get multiple plots of K_out from K_in
--> Saved 1-to-1 plot: kernel_1to1_plots\kout_vs_kin_epoch_055.png (Spearman ρ=0.8472, Pearson r=0.9292)
Epoch [056/500] (1075.6s) | 1-to-1 Loss: 0.12260 | CNN Tr Acc: 96.08% |
Epoch [057/500] (1131.2s) | 1-to-1 Loss: 0.11782 | CNN Tr Acc: 96.42% |
Calls for further research , on how to get a Trainable Kernel on x axis that perfectly creates
a one to one map of K_in and K_out without using any CNN , just parameter sharing to avoid overfitting , but this is the result gotten till now , and can be taken as the research implementation of the same name
