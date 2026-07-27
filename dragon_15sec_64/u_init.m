function u_init=u_init(tau0,psf,mask,mtx,mtxi,gamma) 
    [bin, ~, N] = size(tau0);
    max_iters =1;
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
    A0 = @(x) real((square2cube(mtxi*cube2square(trim_array1(real(ifftshift(Ftfun(psfFT .* Ffun(pad_array2(pad_array1(x))))))))))).*mask;
    AT = @(x) trim_array1(real(ifftshift(Ftfun(psfFT1 .* Ffun(pad_array2(pad_array1(square2cube(mtx*cube2square(x)))))))));
%     [Anorm, Asmall]= compute_operator_norm(A0, AT, [bin N N]);
%     save('data/Anorm_dragon15sec64_64', 'Anorm', 'Asmall');   
    load('data/Anorm_dragon15sec64_64.mat');
    Anormmask = Anorm;
    alphainitmask =(Anormmask).^2;
    k=1;
    u0_init=tau0*0;mu_previous=1;
    u_init=u0_init;u0_previous=u0_init;x=u0_init;
    while(k<=max_iters)
    tic
    z=x-(AT(A0(x)-tau0))./alphainitmask;
    zz=abs(z);
    zz(zz==0)=1;
    u_init=z.*max(zz-gamma./alphainitmask,0)./zz;
    mu=(1+sqrt(1+4*mu_previous^2))/2;
    x = u_init + ((mu_previous-1)/mu)*(u_init-u0_previous);
    mu_previous=mu;
    u0_previous=u_init;
    k=k+1;
    times(k)=toc;
    end
end