"""Console script for pytorch_redfish dev and debug."""

import typer
from rich.console import Console
import warnings

import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
from pytorch_redfish import utils, RedFish

warnings.filterwarnings("ignore", category=UserWarning)

app = typer.Typer()
console = Console()


@app.command()
def debug():
    """Console script for pytorch_redfish."""
    torch.manual_seed(42)
    num_epochs = 5
    print_freq = 25
    import cli_utils
    console.print("Debugging...")
    model, loss_fn = cli_utils.load_debug_model()
    preconditioner = RedFish(model, loss_fn, method="exact")
    optimizer = SGD(model.parameters(), lr=0.001, momentum=0.9)
    scheduler = StepLR(optimizer, step_size=1, gamma=0.5)
    # optimizer = AdamW(model.parameters(), lr=1e-3)
    data = cli_utils.load_data(batch_size=250)
    for epoch in tqdm(range(num_epochs), desc="Epochs", unit=" epoch"):
        # console.print(f"Epoch {epoch+1}/{num_epochs}")
        pb = tqdm(data, desc="Batches", unit=" batch")

        for batch_ix, (features, labels) in enumerate(pb):
            utils.prepare_precondition_step(model, preconditioner, features)

            outputs = model(features)
            pre_loss = loss_fn(outputs, labels)
            pb.set_postfix({"loss": pre_loss.item()})
            # if batch_ix % print_freq == 0:
                # console.print(f"Initial loss: {pre_loss.item():.4f}")
            pre_loss.backward()
            preconditioner.step()
            optimizer.step()
            optimizer.zero_grad()

            # if batch_ix % print_freq == 0:
            #     outputs = model(features)
            #     post_loss = loss_fn(outputs, labels)
                # pb.set_postfix({"post loss": post_loss.item()})
                # console.print(f"Post-preconditioner loss: {post_loss.item():.4f}")
        scheduler.step()

    console.print("Debugging complete.")

@app.command()
def test():
    """Console script for pytorch_redfish."""
    console.print("Replace this message by putting your code into "
               "pytorch_redfish.cli.main")
    console.print("See Typer documentation at https://typer.tiangolo.com/")


if __name__ == "__main__":
    app()
