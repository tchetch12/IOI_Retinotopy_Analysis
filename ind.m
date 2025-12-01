function [phi, rho, gamma, SNR] = ind(psi, a, ev, k, p)
%IND Indicator function method for periodic IOI data.
%
% Inputs:
%   psi - spatial PCA vectors  [M x numComp]
%   a   - temporal PCA coeffs  [N x numComp]
%   ev  - PCA eigenvalues      [numComp x 1]
%   k   - frames per cycle (conditions)
%   p   - noise weight (optional, default = 4)
%
% Outputs:
%   phi  - indicator spatial maps
%   rho  - indicator temporal signals
%   gamma- generalized eigenvalues
%   SNR  - signal-to-noise ratio per component

    if nargin < 5
        p = 4;
    end

    [N, num] = size(a);
    t = N / k;

    % Diagonal matrix of sqrt eigenvalues
    S = diag(ev(1:num).^0.5);

    %% Condition averages 
    condavg = zeros(k, num);
    for i = 1:k
        rows = (1:t) + (i-1)*t;
        condavg(i,:) = mean(a(rows,:), 1);
    end
    abar = mean(a, 1);

    %% Signal covariance matrix Cs
    Cs = zeros(num, num);
    for i = 1:k
        d = condavg(i,:) - abar;
        Cs = Cs + (d.') * d;
    end
    Cs = Cs / (k - 1);

    %% Noise covariance matrix Cn
    ahat = zeros(size(a));
    for i = 1:k
        rows = (1:t) + (i-1)*t;
        ahat(rows,:) = repmat(condavg(i,:), t, 1);
    end

    Cn = zeros(num, num);
    for i = 1:k
        rows = (1:t) + (i-1)*t;
        d = a(rows,:) - ahat(rows,:);
        Cn = Cn + (d.') * d;
    end
    Cn = Cn / (N - k);

    %% Generalized eigenproblem
    A = S*Cs*S - p*(S*Cn*S);
    [beta, D] = eig(A);
    gamma_all = diag(D);

    idx = (gamma_all > 0);
    if ~any(idx)
        phi  = [];
        rho  = [];
        gamma = [];
        SNR  = [];
        return;
    end

    beta  = beta(:, idx);
    gamma = gamma_all(idx);

    %% Indicator maps and time courses
    phi = psi * beta;
    rho = (a - repmat(mean(a,1), N, 1)) * S * beta;

    %% SNR estimation (was sumsq)
    Dtmp = rho;
    Dtmp = reshape(Dtmp, t, k, size(Dtmp,2));
    nComp = size(Dtmp, 3);

    MSG = zeros(1, nComp);
    MSE = zeros(1, nComp);

    for i = 1:nComp
        cond_means = mean(Dtmp(:,:,i), 1);
        MSG(i) = var(cond_means, 1);

        v = var(Dtmp(:,:,i), 1);
        MSE(i) = mean(v);
    end

    SNR = MSG ./ MSE;
end
