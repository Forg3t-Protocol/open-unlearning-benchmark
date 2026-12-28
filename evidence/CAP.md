# A separate document integrity check

1. Open [the synthetic CAP case](https://cap.forg3t.io/verify/ff3e13f0b1b5) and select **Check it yourself**. Save the original JSON without reformatting it.
2. From the repository root, run `python evidence/check.py --cap forg3t-artifact-ff3e13f0b1b5.json`. This mode needs only the Python standard library.
3. Compare the expected digest in the script against the [uVerify certificate](https://app.uverify.io/verify/ecb84b9becb4380000062acc5384cb0809f74bdbec3f5f433e34523b509f127b) and [transaction](https://cardanoscan.io/transaction/d8e2cf2ed9ae8a3ad03be36161fe31163052bf5f8ffe917266d4e5a30162018d). Check the network, issuer and date separately. This case uses a single document digest. Do not substitute a batch root.
4. Add a space to a copy. The exact-byte check must reject it even though it still parses as JSON.

This exercise verifies file equality to a known digest. It does not validate model behavior or certify the new experiment. No wallet, key or transaction is needed.
