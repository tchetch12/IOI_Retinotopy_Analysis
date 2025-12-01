function [psi, a, ev] = pca(f, N)
%PCA  Temporal PCA for IOI data.
%
% Inputs:
%   f : [frames x pixels]
%   N : number of components (optional)
%
% Outputs:
%   psi : spatial PCA maps
%   a   : temporal PCA coefficients
%   ev  : eigenvalues

    [T, P] = size(f);

    if T > P
        error('Number of frames exceeds number of pixels.');
    end

    if nargin < 2, N = T; end
    N = min(N, T);

    C = f * f.';              % temporal correlation
    [V,D] = eig(C);
    ev_all = diag(D);

    [ev_sorted, idx] = sort(ev_all, 'descend');
    a = V(:, idx(1:N));       % temporal eigenvectors
    ev = ev_sorted(1:N);

    psi = f.' * a * diag(ev.^(-0.5));   % spatial eigenvectors
end
