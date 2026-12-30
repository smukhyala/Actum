for k in range(20):

    # forward pass
    ypred = n(x)
    loss = (ypred - y).pow(2).sum()

    # backward pass
    for p in n.parameters():
        p.grad = 0.0
    loss.backward()

    #update weights
    for p in n.parameters():
        p.data -= p.grad * 0.1

    print(k, loss.data)