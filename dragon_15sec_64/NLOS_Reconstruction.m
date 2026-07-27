function u=NLOS_Reconstruction(psf,mask,mtx,mtxi,tau0,u_init,lambda_I,lambda_D,gamma,lambda,rho,r1,r2,r3,eta)
k=1;
max_iters=120;
[bin,~,N] = size(u_init);
I=zeros(N,N);I = gpuArray(single(I));D=I*0;
lambda31=I*0;lambda32=I*0;lambda21=I*0;lambda22=I*0;lambda23=I*0;lambda11=I*0;lambda12=I*0;u_surface =u_init*0;
u=u_init;u_previous=u_init;uu=u_init;mu_previous=1;
in_dex=find(mask==0);
for i=1:N
    for j=1:N
       A1(i,j) = -2*(r1)*( cos(2*pi*i/N)+cos(2*pi*j/N)-2 )+4*(r2)*( cos(2*pi*i/N)+cos(2*pi*j/N)-2 ).^2 + lambda_D;
       A2(i,j)= -2*(r3)*( cos(2*pi*i/N)+cos(2*pi*j/N)-2 ) + lambda_I;
   end
end
A1=gpuArray(single(A1));
A2=gpuArray(single(A2));
square2cube = @(x) reshape(x,[],N,N);
cube2square = @(x) x(:,:);
Ffun = @(x)  fftn(x);
Ftfun = @(x) ifftn(x);
pad_array1 = @(x) padarray(x, [bin/2, N/2-1, N/2-1],'pre');
pad_array2 = @(x) padarray(x, [bin/2, N/2+1, N/2+1],'post');
trim_array1 = @(x) x(bin/2+1:3*bin/2, N/2:3*N/2-1, N/2:3*N/2-1);
psf = permute(psf,[3 2 1]);
psf1 = padarray(psf,[0,1,1],'pre');
psfFT = fftn(psf1);
psfFT1 = fftn(padarray(flip(flip(flip(psf,1),2),3),[0,1,1],'pre'));
A = @(x) real((square2cube(mtxi*cube2square(trim_array1(real(ifftshift(Ftfun(psfFT .* Ffun(pad_array2(pad_array1(x)))))))))));
AT = @(x) trim_array1(real(ifftshift(Ftfun(psfFT1 .* Ffun(pad_array2(pad_array1(square2cube(mtx*cube2square(x)))))))));
%[Anorm, Asmall]= compute_operator_norm(A, AT, [bin N N]);
%save('data/Anorm_dragon64.mat', 'Anorm', 'Asmall');  
load('data/Anorm_dragon15sec64_64.mat')
alphainit=((Anorm).^2+lambda);

Au=A(u);
tau=(rho*tau0+Au)/(rho+1);
tau(in_dex) = Au(in_dex);
tau=max(tau,0);
while k<=max_iters
tic
%solve v problem  
Dx = dxf(D);
Dy = dyf(D);
bta = 1./ sqrt(1 + Dx.^2 + Dy.^2);
afax = dxf(bta);
afay = dyf(bta);
afa = sqrt(afax.^2 + afay.^2);
xx = dxf(D) + lambda11/r1;
xy = dyf(D) + lambda12/r1;
x = sqrt(xx.^2 + xy.^2);
x(x==0) = 1;
x = max(x - afa/r1,0)./x;
x1 = xx.*x;
x2 = xy.*x;

%solve w problem
yx = dxxf(D) + lambda21/r2;
yy = dxyf(D) + lambda22/r2;
yz = dyyf(D) + lambda23/r2;
y = sqrt(yx.^2 + 2*yy.^2 + yz.^2);
y(y==0) = 1;
y = max(y - bta/r2,0)./y;
y1 = yx.*y;
y2 = yy.*y;
y3 = yz.*y;

%solve D problem
depth_data = single(u > 0);
j = 1:bin;
depth_data(j,:,:) = j.' .* depth_data(j,:,:);
loc = single(squeeze(sum(u,1)) > 0);
depth_data(depth_data ~= 0) = depth_data(depth_data ~= 0) - 1;
depth_2D=weighted_summation_new(u.^4, loc, depth_data);

Du=round(depth_2D);
g = Du.*lambda_D+ dxxb(r2*y1-lambda21) + 2*dxyb(r2*y2-lambda22) + dyyb(r2*y3-lambda23)- dxb(r1*x1-lambda11) - dyb(r1*x2-lambda12);
g = fftn(g);
D = real(ifftn(g./A1));
D=max(0,D);

%solve q problem
Ix = dxf(I);
Iy = dyf(I);
qx = Ix + lambda31/r3;
qy = Iy + lambda32/r3;
q = sqrt(qx.^2 + qy.^2);
q(q==0) = 1;
q = max(q - eta/r3,0)./q;
q1 = qx.*q;
q2 = qy.*q;


D_rounded = round(D);
Iu = weighted_summation_new(u.^4, loc, u);

h = Iu.*lambda_I - dxb(r3*q1-lambda31) - dyb(r3*q2-lambda32);
h = fftn(h);
I = real(ifftn(h./A2));
I=max(0,I);

%compute u_surface
D_rounded(D_rounded~= 0) = D_rounded(D_rounded ~= 0) + 1;
% Create a matrix of linear indices
[J, JJ] = ndgrid(1:size(D_rounded, 1), 1:size(D_rounded, 2));
valid_indices = D_rounded >1 & D_rounded < size(u_surface, 1);
% Compute linear indices, but only for valid elements of D_rounded
linear_indices = sub2ind(size(u_surface), D_rounded(valid_indices), J(valid_indices), JJ(valid_indices));
u_surface(linear_indices) = I(valid_indices);

%solve u problem
z=uu-(AT(A(uu)-tau)+lambda.*(uu-u_surface))./alphainit;
zz=abs(z);
zz(zz==0)=1;                      
u=z.*max(zz-gamma./alphainit,0)./zz;
u=max(u,0);
mu=(1+sqrt(1+4*mu_previous^2))/2;
uu = u + ((mu_previous-1)/mu)*(u-u_previous);
mu_previous=mu;
u_previous=u;

%solve tau problem
Au=A(u);
tau=(rho*tau0+Au)/(rho+1);
tau(in_dex) = Au(in_dex);
tau=max(tau,0);
%update langrange operators
lambda11 = lambda11 - r1*(x1 - dxf(D));
lambda12 = lambda12 - r1*(x2 - dyf(D));
lambda21 = lambda21 - r2*(y1 - dxxf(D));
lambda22 = lambda22 - r2*(y2 - dxyf(D));
lambda23 = lambda23 - r2*(y3 - dyyf(D));
lambda31 = lambda31 - r3*(q1 - dxf(I));
lambda32 = lambda32 - r3*(q2 - dyf(I));

times1(k) = toc;

%plot
  vol(:,:,:) = gather(abs(u(:,:,:)));
  vol(end-260:end, :, :) = 0;
  vol(:, :, end-4:end) = 0;%右
  vol(:,:,1:7) = 0;
  vol(:, end-13:end,:) = 0;
%   if mod(k,10) == 0
%      fprintf('outiter: %d, Elapsed: %.01f\n',k, times1(k));            
%   end
%  figure(1);draw3D(gather(vol),0.5,0.1,1);drawnow
k=k+1;
end
realgate = max(vol(:))*0.2;
u = vol.*(abs(vol)>realgate);
u = gather(u);
end

