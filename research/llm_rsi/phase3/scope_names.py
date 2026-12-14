"""Public descriptors for families of scoped SQL identifiers."""

# Lines describe one business entity using six ways a product might name it.
ENTITIES="""customer|buyer|client|purchaser|shopper|patron
vendor|supplier|seller|merchant|provider|trading partner
employee|staff member|worker|personnel record|team member|hire
company|business|firm|organization|corporation|enterprise
vehicle|car|truck|motor vehicle|fleet unit|automobile
shipment|delivery|consignment|dispatch|load|freight movement
parcel|package|box|carton|packet|mail item
warehouse|depot|stockroom|storehouse|fulfillment center|storage facility
invoice|bill|billing statement|receivable|charge note|payment request
payment|remittance|fund transfer|settlement|disbursement|money transfer
refund|reimbursement|repayment|cash return|money back|returned funds
bank account|checking account|deposit account|banking record|current account|savings account
sales order|purchase|order|sales transaction|customer order|shop order
product|item|merchandise|catalog entry|goods|stock item
offer|promotion|deal|special|discount campaign|sale event
reservation|booking|appointment|scheduled visit|time slot|reserved place
contract|agreement|pact|legal instrument|business arrangement|signed terms
license|permit|authorization|entitlement|permission|clearance
building|property|premises|structure|real estate|facility
machine|equipment|device|apparatus|hardware|instrument
message|communication|mail|correspondence|notification|email
article|publication|post|story|news piece|blog entry
meeting|conference|session|gathering|discussion|call
project|initiative|program|undertaking|work stream|venture
ticket|support request|case|help issue|incident|service request
task|job|assignment|action item|work item|duty
course|class|training unit|subject|lesson|teaching module
student|pupil|learner|trainee|enrollee|participant
patient|care recipient|hospital attendee|medical client|person in care|treated individual
prescription|medication order|drug script|pharmacy instruction|medicine request|prescribed treatment
room|chamber|suite|lodging unit|guest space|accommodation
flight|air journey|plane trip|air service|scheduled departure|airline route"""

ACTIONS="""creation|registration|new entry|setup|addition|initial record
removal|deletion|purge|erasure|discard|destruction
change|modification|edit|update|revision|amendment
check|verification|review|inspection|validation|audit
approval|authorization|acceptance|sign off|confirmation|consent
refusal|rejection|denial|decline|veto|disapproval
transfer|handoff|move|relocation|reassignment|handover
recovery|restoration|reinstatement|rescue|return to service|reactivation
export|outbound copy|download|data extraction|release of data|external snapshot
import|intake|inbound copy|data loading|ingest|upload
link|association|connection|attachment|binding|pairing
split|separation|division|breakup|partition|subdivision"""

# Unrelated namespaces can be shared by two tables.
OFFICES="north south west east hq admin core ops finance backoffice cloud portal external regional archive mobile".split()
NAMES=("number","code","reference","identifier","ticket","key","sequence","id")
ENTITY=tuple(tuple(x.split("|")) for x in ENTITIES.splitlines())
ACTION=tuple(tuple(x.split("|")) for x in ACTIONS.splitlines())


def descriptor(a,b,i,j,office,name,style):
    x,y=ENTITY[a][i],ACTION[b][j]
    unit,kind=OFFICES[office],NAMES[name]
    return (f"{unit}: {x} {y} {kind}",
            f"{unit} / {y} of {x} / {kind}",
            f"{kind} for {y} ({x}) in {unit}",
            f"{unit}_{x}_{y}_{kind}".replace(" ","_"),
            f"{unit} logs {x}. {y} {kind}.",
            f"{x} in {unit} - {kind} of {y}")[style]
