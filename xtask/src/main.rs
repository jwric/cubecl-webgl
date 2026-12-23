mod commands;
mod pages;

use commands::browser::BrowserCmdArgs;
use tracel_xtask::prelude::*;

#[macros::base_commands]
pub enum Command {
    /// Test and measure cubecl-webgl in a headless browser.
    Browser(BrowserCmdArgs),
}

fn main() -> anyhow::Result<()> {
    let (args, environment) = init_xtask::<Command>(parse_args::<Command>()?)?;
    match args.command {
        Command::Browser(cmd_args) => cmd_args.run(),
        _ => dispatch_base_commands(args, environment),
    }
}
